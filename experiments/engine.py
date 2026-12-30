#!/usr/bin/env python3
"""Phase 1 Decisive Fair-Baseline Control Engine for D-C3WD.

Implements unified inputs, unified anchor selection, unified forward title-mention regex,
gzipped raw-ranking caching, fair title-aware baselines (RRF+TitleBonus, Direct-Insert),
D-C3WD variants, forward-mention noise diagnostics, cross-dataset depth reversal checks,
and fast vectorized 10,000-resample paired bootstrap 95% CIs.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

GRANS = ["coarse", "medium", "fine"]


# ---------------------------------------------------------------------------
# 1. Title Matching & Utility Primitives (100% identical to Stage 2A/2B/2C/3)
# ---------------------------------------------------------------------------
def clean_title_for_wb(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)$", "", str(title)).strip()


def wb_mentions(src_text: str, tgt_title: str) -> float:
    ct = clean_title_for_wb(tgt_title)
    if len(ct) < 3:
        return 0.0
    return (
        1.0
        if re.search(r"(?<!\w)" + re.escape(ct) + r"(?!\w)", src_text, flags=re.I)
        is not None
        else 0.0
    )


def normalize_text_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def build_survival_profiles_from_rankings(
    per_gran_list: dict[str, list[tuple[str, float]]],
    k_val: int | None,
) -> dict[str, dict[str, int]]:
    """Build pid -> {gran: 1-based rank} truncated at k_val."""
    profiles: dict[str, dict[str, int]] = {}
    for g, ranked in per_gran_list.items():
        sliced = ranked if k_val is None else ranked[:k_val]
        for rank_idx, (pid, _score) in enumerate(sliced, 1):
            profiles.setdefault(pid, {})[g] = rank_idx
    return profiles


def compute_censoring_bounds(
    profiles: dict[str, dict[str, int]],
    k_l_map: dict[str, int],
    N: int,
    k: int = 60,
):
    grans = list(k_l_map.keys())
    L: dict[str, float] = {}
    U: dict[str, float] = {}
    s_rrf: dict[str, float] = {}
    meta: dict[str, tuple[int, int]] = {}
    for pid, g_ranks in profiles.items():
        obs = [g for g in grans if g in g_ranks]
        miss = [g for g in grans if g not in g_ranks]
        s_sum = sum(1.0 / (k + g_ranks[g]) for g in obs)
        s_rrf[pid] = s_sum
        L[pid] = s_sum + sum(1.0 / (k + N) for _ in miss)
        U[pid] = s_sum + sum(1.0 / (k + min(k_l_map[g] + 1, N)) for g in miss)
        meta[pid] = (len(obs), min(g_ranks.values()) if obs else N + 1)
    return L, U, s_rrf, meta


def select_unified_anchors(
    pids: list[str],
    L: dict[str, float],
    meta: dict[str, tuple[int, int]],
    m_anchors: int = 2,
) -> list[str]:
    """Unified anchor selection: top-m multi-list candidates sorted by (-L, -n_lists, min_rank, pid)."""
    tie_key = lambda p: (-meta[p][0], meta[p][1], p)
    consensus = [p for p in pids if meta[p][0] >= 2]
    consensus.sort(key=lambda p: (-L[p], tie_key(p)))
    return consensus[:m_anchors]


def compute_forward_mentions(
    pids: list[str],
    anchors: list[str],
    coarse_info: dict[str, dict[str, str]],
) -> dict[str, float]:
    r"""Compute forward mention indicator B_fwd(p) = max_{a in A \ {p}} I(a mentions p.title)."""
    b_map: dict[str, float] = {}
    anchor_set = set(anchors)
    for p in pids:
        elig = [a for a in anchors if a != p]
        if not elig:
            b_map[p] = 0.0
            continue
        p_title = coarse_info[p]["title"]
        b_map[p] = max(wb_mentions(coarse_info[a]["text"], p_title) for a in elig)
    return b_map


# ---------------------------------------------------------------------------
# 2. Fusion Methods (Static + Fair Title Baselines + D-C3WD Family)
# ---------------------------------------------------------------------------
def fuse_static_2x2(
    profiles: dict[str, dict[str, int]],
    agg: str = "sum",
    k: int = 60,
) -> list[dict[str, Any]]:
    out = []
    for pid, g_ranks in profiles.items():
        n_layers = len(g_ranks)
        s_sum = sum(1.0 / (k + r) for r in g_ranks.values())
        score = s_sum if agg == "sum" else (s_sum / max(1, n_layers))
        out.append(
            {
                "pid": pid,
                "score": float(score),
                "n_layers": n_layers,
                "min_rank": min(g_ranks.values()),
            }
        )
    out.sort(key=lambda x: (-x["score"], -x["n_layers"], x["min_rank"], x["pid"]))
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def fuse_combmnz(
    profiles: dict[str, dict[str, int]],
    per_gran_scores: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    out = []
    for pid, g_ranks in profiles.items():
        obs_g = list(g_ranks.keys())
        s = sum(per_gran_scores[g].get(pid, 0.0) for g in obs_g) * len(obs_g)
        out.append(
            {
                "pid": pid,
                "score": float(s),
                "n_layers": len(obs_g),
                "min_rank": min(g_ranks.values()),
            }
        )
    out.sort(key=lambda x: (-x["score"], -x["n_layers"], x["min_rank"], x["pid"]))
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def fuse_rrf_title_bonus(
    profiles: dict[str, dict[str, int]],
    k_l_map: dict[str, int],
    N: int,
    coarse_info: dict[str, dict[str, str]],
    K: int = 5,
    k: int = 60,
    m_anchors: int = 2,
    alpha: float = 0.30,
    b_map_pre: dict[str, float] | None = None,
    anchors_pre: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fair Title Baseline A: RRF(k=60) + scaled forward title bonus for non-anchors (NO [L, U] bounds)."""
    pids = list(profiles.keys())
    if not pids:
        return []
    L, _U, s_rrf, meta = compute_censoring_bounds(profiles, k_l_map, N=N, k=k)
    tie_key = lambda p: (-meta[p][0], meta[p][1], p)

    if len(pids) <= K:
        ordered = sorted(pids, key=lambda p: (-s_rrf[p], tie_key(p)))
        return [{"pid": p, "score": s_rrf[p], "rank": i + 1} for i, p in enumerate(ordered)]

    anchors = (
        anchors_pre
        if anchors_pre is not None
        else select_unified_anchors(pids, L, meta, m_anchors=m_anchors)
    )
    anchor_set = set(anchors)
    b_map = (
        b_map_pre
        if b_map_pre is not None
        else compute_forward_mentions(pids, anchors, coarse_info)
    )

    rrf_desc = sorted(s_rrf.values(), reverse=True)
    s_scale_rrf = max(rrf_desc[0] - rrf_desc[K - 1], 1e-6)

    S = {
        p: s_rrf[p] + (0.0 if p in anchor_set else alpha * s_scale_rrf * b_map[p])
        for p in pids
    }
    ordered = sorted(pids, key=lambda p: (-S[p], tie_key(p)))
    return [{"pid": p, "score": S[p], "rank": i + 1} for i, p in enumerate(ordered)]


def fuse_rrf_fixed_bonus(
    profiles: dict[str, dict[str, int]],
    k_l_map: dict[str, int],
    N: int,
    coarse_info: dict[str, dict[str, str]],
    K: int = 5,
    k: int = 60,
    m_anchors: int = 2,
    bonus_lists: float = 1.0,
    b_map_pre: dict[str, float] | None = None,
    anchors_pre: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fair Title Baseline A2: RRF(k=60) + fixed additive bonus = bonus_lists * 1/(k+1)
    for forward-mentioned non-anchors (NO [L, U] bounds, NO scale factor)."""
    pids = list(profiles.keys())
    if not pids:
        return []
    L, _U, s_rrf, meta = compute_censoring_bounds(profiles, k_l_map, N=N, k=k)
    tie_key = lambda p: (-meta[p][0], meta[p][1], p)

    if len(pids) <= K:
        ordered = sorted(pids, key=lambda p: (-s_rrf[p], tie_key(p)))
        return [{"pid": p, "score": s_rrf[p], "rank": i + 1} for i, p in enumerate(ordered)]

    anchors = (
        anchors_pre
        if anchors_pre is not None
        else select_unified_anchors(pids, L, meta, m_anchors=m_anchors)
    )
    anchor_set = set(anchors)
    b_map = (
        b_map_pre
        if b_map_pre is not None
        else compute_forward_mentions(pids, anchors, coarse_info)
    )
    fixed_delta = bonus_lists / (k + 1.0)
    S = {
        p: s_rrf[p] + (0.0 if p in anchor_set else fixed_delta * b_map[p])
        for p in pids
    }
    ordered = sorted(pids, key=lambda p: (-S[p], tie_key(p)))
    return [{"pid": p, "score": S[p], "rank": i + 1} for i, p in enumerate(ordered)]


def fuse_direct_insert(
    profiles: dict[str, dict[str, int]],
    k_l_map: dict[str, int],
    N: int,
    coarse_info: dict[str, dict[str, str]],
    K: int = 5,
    k: int = 60,
    m_anchors: int = 2,
    b_map_pre: dict[str, float] | None = None,
    anchors_pre: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fair Title Baseline B: Keep top-m anchors fixed, insert all forward-mentioned non-anchors
    immediately after anchors (ordered by RRF), then fill remaining unlinked candidates by RRF.
    """
    pids = list(profiles.keys())
    if not pids:
        return []
    L, _U, s_rrf, meta = compute_censoring_bounds(profiles, k_l_map, N=N, k=k)
    tie_key = lambda p: (-meta[p][0], meta[p][1], p)

    if len(pids) <= K:
        ordered = sorted(pids, key=lambda p: (-s_rrf[p], tie_key(p)))
        return [{"pid": p, "score": s_rrf[p], "rank": i + 1} for i, p in enumerate(ordered)]

    anchors = (
        anchors_pre
        if anchors_pre is not None
        else select_unified_anchors(pids, L, meta, m_anchors=m_anchors)
    )
    anchor_set = set(anchors)
    b_map = (
        b_map_pre
        if b_map_pre is not None
        else compute_forward_mentions(pids, anchors, coarse_info)
    )

    mentioned = [p for p in pids if p not in anchor_set and b_map[p] > 0.5]
    unmentioned = [p for p in pids if p not in anchor_set and b_map[p] <= 0.5]
    mentioned.sort(key=lambda p: (-s_rrf[p], tie_key(p)))
    unmentioned.sort(key=lambda p: (-s_rrf[p], tie_key(p)))

    ordered = list(anchors) + mentioned + unmentioned
    # Assign monotonic tier scores for downstream compatibility
    out = []
    for i, p in enumerate(ordered):
        tier = 2.0 if p in anchor_set else (1.0 if b_map[p] > 0.5 else 0.0)
        out.append({"pid": p, "score": tier + s_rrf[p], "rank": i + 1})
    return out


def fuse_dc3wd(
    profiles: dict[str, dict[str, int]],
    k_l_map: dict[str, int],
    N: int,
    coarse_info: dict[str, dict[str, str]],
    K: int = 5,
    k: int = 60,
    m_anchors: int = 2,
    alpha: float = 0.30,
    skip_neg: bool = False,
    b_map_pre: dict[str, float] | None = None,
    anchors_pre: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Locked D-C3WD (beta=1.0, forward title mentions). Default skip_neg=False for exact full-union MRR."""
    pids = list(profiles.keys())
    if not pids:
        return [], {"n_pos": 0, "n_bnd": 0, "n_neg": 0, "anchors": []}

    L, U, _s_rrf, meta = compute_censoring_bounds(profiles, k_l_map, N=N, k=k)
    tie_key = lambda p: (-meta[p][0], meta[p][1], p)

    if len(pids) <= K:
        ordered = sorted(pids, key=lambda p: (-L[p], tie_key(p)))
        return [{"pid": p, "score": L[p], "rank": i + 1} for i, p in enumerate(ordered)], {
            "n_pos": len(pids),
            "n_bnd": 0,
            "n_neg": 0,
            "anchors": ordered[:m_anchors],
        }

    L_desc = sorted(L.values(), reverse=True)
    s_scale = max(L_desc[0] - L_desc[K - 1], 1e-6)
    anchors = (
        anchors_pre
        if anchors_pre is not None
        else select_unified_anchors(pids, L, meta, m_anchors=m_anchors)
    )
    anchor_set = set(anchors)

    # Always compute 3WD partition counts for diagnostics
    U_tilde = {p: U[p] + (0.0 if p in anchor_set else alpha * s_scale) for p in pids}
    pos, neg, bnd = set(), set(), set()
    for p in pids:
        c_beat = sum(1 for q in pids if q != p and U_tilde[q] >= L[p] - 1e-12)
        c_lose = sum(1 for q in pids if q != p and L[q] > U_tilde[p] + 1e-12)
        if c_beat < K:
            pos.add(p)
        if c_lose >= K:
            neg.add(p)
        if p not in pos and p not in neg:
            bnd.add(p)

    eval_set = (
        bnd | {p for p in pos if ((U[p] - L[p]) > 1e-12 or p not in anchor_set)}
        if skip_neg
        else set(pids)
    )
    b_map = (
        b_map_pre
        if b_map_pre is not None
        else compute_forward_mentions(pids, anchors, coarse_info)
    )

    S = {}
    for p in pids:
        b_val = b_map[p] if p in eval_set else 0.0
        S[p] = L[p] + b_val * (U[p] - L[p]) + (0.0 if p in anchor_set else alpha * s_scale * b_val)

    ordered = sorted(pids, key=lambda p: (-S[p], tie_key(p)))
    diag = {"n_pos": len(pos), "n_bnd": len(bnd), "n_neg": len(neg), "anchors": anchors}
    return [{"pid": p, "score": S[p], "rank": i + 1} for i, p in enumerate(ordered)], diag


# ---------------------------------------------------------------------------
# 3. Metrics & Fast Vectorized Paired Bootstrap (10,000 resamples)
# ---------------------------------------------------------------------------
def all_support_recall_at_k(ranked_pids: list[str], gold_set: set[str], k: int = 5) -> float:
    if not gold_set:
        return 0.0
    return 1.0 if gold_set.issubset(set(ranked_pids[:k])) else 0.0


def recall_at_k(ranked_pids: list[str], gold_set: set[str], k: int = 5) -> float:
    if not gold_set:
        return 0.0
    return len(gold_set & set(ranked_pids[:k])) / len(gold_set)


def mrr_score(ranked_pids: list[str], gold_set: set[str]) -> float:
    for idx, pid in enumerate(ranked_pids, 1):
        if pid in gold_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_pids: list[str], gold_set: set[str], k: int = 5) -> float:
    if not gold_set:
        return 0.0
    dcg = 0.0
    for idx, pid in enumerate(ranked_pids[:k], 1):
        if pid in gold_set:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def sg_fsr_at_k(
    ranked_pids: list[str],
    profile: dict[str, dict[str, int]],
    gold_set: set[str],
    k: int = 5,
) -> float:
    """Single-granularity false survival rate: share of top-k slots occupied by
    distractors observed in exactly one list."""
    top = ranked_pids[:k]
    if not top:
        return 0.0
    bad = sum(
        1
        for pid in top
        if pid not in gold_set and len(profile.get(pid, {})) == 1
    )
    return bad / len(top)


def paired_bootstrap_ci_batch(
    diff_dict: dict[Any, np.ndarray],
    n_resamples: int = 10000,
    seed: int = 42,
    chunk_size: int | None = None,
) -> dict[Any, dict[str, float | bool]]:
    """Exact paired bootstrap across many (key -> diff_vector) pairs simultaneously via BLAS.
    Mathematically identical to calling paired_bootstrap_ci with the same resample draws,
    while achieving >100x speedup on n=12,576 benchmarks."""
    if not diff_dict:
        return {}
    keys = list(diff_dict.keys())
    D = np.vstack([np.asarray(diff_dict[k], dtype=np.float64) for k in keys])  # (P, n)
    P, n = D.shape
    obs = D.mean(axis=1)
    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, P), dtype=np.float64)
    eff_chunk = (
        chunk_size
        if chunk_size is not None
        else max(100, min(500, 4_000_000 // max(1, n)))
    )
    pos = 0
    while pos < n_resamples:
        cur = min(eff_chunk, n_resamples - pos)
        idx = rng.integers(0, n, size=(cur, n))
        flat = (idx + np.arange(cur)[:, None] * n).ravel()
        W = np.bincount(flat, minlength=cur * n).reshape(cur, n).astype(np.float64)
        means[pos : pos + cur] = (W @ D.T) / n
        pos += cur
    lo = np.quantile(means, 0.025, axis=0)
    hi = np.quantile(means, 0.975, axis=0)
    return {
        keys[i]: {
            "diff": float(obs[i]),
            "ci_low": float(lo[i]),
            "ci_high": float(hi[i]),
            "significant": bool(lo[i] > 0.0 or hi[i] < 0.0),
        }
        for i in range(P)
    }


def paired_bootstrap_ci(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
    chunk_size: int | None = None,
) -> dict[str, float | bool]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff_vec = a - b
    n = len(diff_vec)
    obs = float(diff_vec.mean())
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    eff_chunk = (
        chunk_size
        if chunk_size is not None
        else max(100, min(1000, 4_000_000 // max(1, n)))
    )
    pos = 0
    while pos < n_resamples:
        cur = min(eff_chunk, n_resamples - pos)
        idx = rng.integers(0, n, size=(cur, n))
        means[pos : pos + cur] = diff_vec[idx].mean(axis=1)
        pos += cur
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "diff": obs,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


# ---------------------------------------------------------------------------
# 4. Raw Ranking Cache I/O (gzipped JSONL)
# ---------------------------------------------------------------------------
def save_raw_ranking_cache(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_raw_ranking_cache(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# 5. Unified Phase 1 Evaluation Suite (runs directly from cached raw rankings)
# ---------------------------------------------------------------------------
def evaluate_phase1_suite(
    benchmark_tag: str,
    cached_records: list[dict[str, Any]],
    k_grid: list[tuple[str, int | None]],
    out_dir: str | Path | None = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
    K: int = 5,
    rrf_k: int = 60,
    m_anchors: int = 2,
) -> dict[str, Any]:
    """Run all Phase 1 methods, forward-mention noise diagnostics, depth-reversal tests,
    and paired bootstrap CIs from raw cached rankings."""
    records = sorted(cached_records, key=lambda r: r["qid"])
    n_q = len(records)
    qids = [r["qid"] for r in records]
    qtypes = [r.get("type", "unknown") for r in records]
    bridge_idx = [i for i, t in enumerate(qtypes) if t == "bridge"]
    comp_idx = [i for i, t in enumerate(qtypes) if t == "comparison"]

    rows: list[dict[str, Any]] = []
    mention_diag_rows: list[dict[str, Any]] = []
    per_q_allr5: dict[tuple[str, str], np.ndarray] = {}
    per_q_mrr: dict[tuple[str, str], np.ndarray] = {}
    per_q_ndcg5: dict[tuple[str, str], np.ndarray] = {}

    # Single-granularity coarse baselines (if present in cache)
    for bkey, bname in [("bm25_coarse", "B01_BM25"), ("dense_coarse", "B02_Dense")]:
        if all(bkey in r and r[bkey] for r in records):
            a5 = np.empty(n_q)
            mr = np.empty(n_q)
            nd = np.empty(n_q)
            r5 = np.empty(n_q)
            for i, r in enumerate(records):
                pids_ord = [p for p, _ in r[bkey]]
                gset = set(r["gold_pids"])
                a5[i] = all_support_recall_at_k(pids_ord, gset, K)
                mr[i] = mrr_score(pids_ord, gset)
                nd[i] = ndcg_at_k(pids_ord, gset, K)
                r5[i] = recall_at_k(pids_ord, gset, K)
            per_q_allr5[("Kl_all", bname)] = a5
            per_q_mrr[("Kl_all", bname)] = mr
            per_q_ndcg5[("Kl_all", bname)] = nd
            row = {
                "benchmark": benchmark_tag,
                "n": n_q,
                "setting": "Kl_all",
                "method": bname,
                "AllR@5": float(a5.mean()),
                "Bridge_AllR@5": float(a5[bridge_idx].mean()) if bridge_idx else np.nan,
                "Comp_AllR@5": float(a5[comp_idx].mean()) if comp_idx else np.nan,
                "MRR": float(mr.mean()),
                "nDCG@5": float(nd.mean()),
                "R@5": float(r5.mean()),
                "SG_FSR": 0.0,
                "pos_ratio": np.nan,
                "bnd_ratio": np.nan,
                "neg_ratio": np.nan,
                "avg_ms": 0.0,
            }
            rows.append(row)

    # Method registry
    methods_spec = [
        ("RRF_k60", "static", ("sum", rrf_k)),
        ("Mean_RRF_k60", "static", ("mean", rrf_k)),
        ("NEST_k0", "static", ("mean", 0)),
        ("Sum_MRR_k0", "static", ("sum", 0)),
        ("CombMNZ", "combmnz", None),
        ("RRF_TitleBonus_a030", "rrf_bonus", 0.30),
        ("RRF_TitleBonus_a050", "rrf_bonus", 0.50),
        ("RRF_TitleBonus_a100", "rrf_bonus", 1.00),
        ("RRF_FixedBonus_1list", "rrf_fixed", 1.0),
        ("RRF_FixedBonus_2list", "rrf_fixed", 2.0),
        ("Direct_Insert", "direct_insert", None),
        ("DC3WD_Bound_a0", "dc3wd", 0.0),
        ("DC3WD_a030", "dc3wd", 0.30),
        ("DC3WD_a050", "dc3wd", 0.50),
        ("DC3WD_a100", "dc3wd", 1.00),
    ]

    for k_tag, k_val in k_grid:
        # Build truncated profiles & precompute unified anchors + forward mentions ONCE per (k_tag, q)
        profiles_list: list[dict[str, dict[str, int]]] = []
        per_gran_scores_list: list[dict[str, dict[str, float]]] = []
        kl_maps: list[dict[str, int]] = []
        anchors_list: list[list[str]] = []
        b_maps_list: list[dict[str, float]] = []

        # Forward-mention mechanism diagnostics accumulators
        tot_u = tot_anc_hit = 0
        tot_fwd_all = tot_fwd_gold = tot_fwd_dist = 0
        q_with_fwd_dist = q_with_fwd_gold = q_overflow_top5 = 0
        q_gt_k = 0
        anchor_same_as_rrf = 0

        for r in records:
            rk = r["rankings"]
            prof = build_survival_profiles_from_rankings(rk, k_val)
            pgs = {g: {p: float(sc) for p, sc in rk[g]} for g in GRANS}
            N_q = int(r["N_corpus"])
            kl_map = {g: (N_q if k_val is None else min(k_val, N_q)) for g in GRANS}
            pids = list(prof.keys())
            L, _U, s_rrf, meta = compute_censoring_bounds(prof, kl_map, N=N_q, k=rrf_k)
            tie_key = lambda p: (-meta[p][0], meta[p][1], p)

            if len(pids) <= K:
                ordered_L = sorted(pids, key=lambda p: (-L[p], tie_key(p)))
                anchors = ordered_L[:m_anchors]
                b_map = {p: 0.0 for p in pids}
            else:
                q_gt_k += 1
                anchors = select_unified_anchors(pids, L, meta, m_anchors=m_anchors)
                if "mentions" in r:
                    expected, hits = r["mentions"][k_tag]
                    if expected != anchors:
                        raise ValueError("Cached mentions require the original anchors")
                    hit_set = set(hits)
                    b_map = {p: float(p in hit_set) for p in pids}
                else:
                    b_map = compute_forward_mentions(pids, anchors, r["coarse_info"])

                # Check anchor agreement with pure-RRF anchor selection
                cons_rrf = [p for p in pids if meta[p][0] >= 2]
                cons_rrf.sort(key=lambda p: (-s_rrf[p], tie_key(p)))
                if anchors == cons_rrf[:m_anchors]:
                    anchor_same_as_rrf += 1

            gset = set(r["gold_pids"])
            aset = set(anchors)
            tot_u += len(pids)
            if any(a in gset for a in anchors):
                tot_anc_hit += 1

            non_anc_fwd = [p for p in pids if p not in aset and b_map[p] > 0.5]
            n_fg = sum(1 for p in non_anc_fwd if p in gset)
            n_fd = len(non_anc_fwd) - n_fg
            tot_fwd_all += len(non_anc_fwd)
            tot_fwd_gold += n_fg
            tot_fwd_dist += n_fd
            if n_fd > 0:
                q_with_fwd_dist += 1
            if n_fg > 0:
                q_with_fwd_gold += 1
            if len(anchors) + len(non_anc_fwd) > K:
                q_overflow_top5 += 1

            profiles_list.append(prof)
            per_gran_scores_list.append(pgs)
            kl_maps.append(kl_map)
            anchors_list.append(anchors)
            b_maps_list.append(b_map)

        mention_diag_rows.append(
            {
                "benchmark": benchmark_tag,
                "n": n_q,
                "setting": k_tag,
                "avg_union_size": round(tot_u / max(1, n_q), 2),
                "anchor_gold_hit_rate": round(tot_anc_hit / max(1, n_q), 4),
                "anchor_L_vs_RRF_exact_agree": round(anchor_same_as_rrf / max(1, q_gt_k), 4),
                "avg_fwd_mentioned_total": round(tot_fwd_all / max(1, n_q), 4),
                "avg_fwd_mentioned_gold": round(tot_fwd_gold / max(1, n_q), 4),
                "avg_fwd_mentioned_distractor": round(tot_fwd_dist / max(1, n_q), 4),
                "fwd_mention_precision": round(tot_fwd_gold / max(1, tot_fwd_all), 4),
                "pct_q_with_fwd_gold": round(q_with_fwd_gold / max(1, n_q), 4),
                "pct_q_with_fwd_distractor": round(q_with_fwd_dist / max(1, n_q), 4),
                "pct_q_direct_insert_overflow_top5": round(q_overflow_top5 / max(1, n_q), 4),
            }
        )

        # Evaluate each method
        for mname, mkind, mparam in methods_spec:
            a5 = np.empty(n_q)
            mr = np.empty(n_q)
            nd = np.empty(n_q)
            r5 = np.empty(n_q)
            fsr = np.empty(n_q)
            pos_tot = bnd_tot = neg_tot = 0

            t0 = time.perf_counter()
            for i, r in enumerate(records):
                prof = profiles_list[i]
                klm = kl_maps[i]
                N_q = int(r["N_corpus"])
                cinfo = r.get("coarse_info", {})
                anc = anchors_list[i]
                bm = b_maps_list[i]

                if mkind == "static":
                    res = fuse_static_2x2(prof, agg=mparam[0], k=mparam[1])
                elif mkind == "combmnz":
                    res = fuse_combmnz(prof, per_gran_scores_list[i])
                elif mkind == "rrf_bonus":
                    res = fuse_rrf_title_bonus(
                        prof, klm, N_q, cinfo, K=K, k=rrf_k, m_anchors=m_anchors,
                        alpha=mparam, b_map_pre=bm, anchors_pre=anc
                    )
                elif mkind == "rrf_fixed":
                    res = fuse_rrf_fixed_bonus(
                        prof, klm, N_q, cinfo, K=K, k=rrf_k, m_anchors=m_anchors,
                        bonus_lists=mparam, b_map_pre=bm, anchors_pre=anc
                    )
                elif mkind == "direct_insert":
                    res = fuse_direct_insert(
                        prof, klm, N_q, cinfo, K=K, k=rrf_k, m_anchors=m_anchors,
                        b_map_pre=bm, anchors_pre=anc
                    )
                elif mkind == "dc3wd":
                    res, dg = fuse_dc3wd(
                        prof, klm, N_q, cinfo, K=K, k=rrf_k, m_anchors=m_anchors,
                        alpha=mparam, skip_neg=False, b_map_pre=bm, anchors_pre=anc
                    )
                    pos_tot += dg["n_pos"]
                    bnd_tot += dg["n_bnd"]
                    neg_tot += dg["n_neg"]
                else:
                    raise ValueError(f"Unknown method kind: {mkind}")

                pids_ord = [x["pid"] for x in res]
                gset = set(r["gold_pids"])
                a5[i] = all_support_recall_at_k(pids_ord, gset, K)
                mr[i] = mrr_score(pids_ord, gset)
                nd[i] = ndcg_at_k(pids_ord, gset, K)
                r5[i] = recall_at_k(pids_ord, gset, K)
                fsr[i] = sg_fsr_at_k(pids_ord, prof, gset, K)

            avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_q)
            per_q_allr5[(k_tag, mname)] = a5
            per_q_mrr[(k_tag, mname)] = mr
            per_q_ndcg5[(k_tag, mname)] = nd

            tot_reg = max(1, pos_tot + bnd_tot + neg_tot)
            rows.append(
                {
                    "benchmark": benchmark_tag,
                    "n": n_q,
                    "setting": k_tag,
                    "method": mname,
                    "AllR@5": float(a5.mean()),
                    "Bridge_AllR@5": float(a5[bridge_idx].mean()) if bridge_idx else np.nan,
                    "Comp_AllR@5": float(a5[comp_idx].mean()) if comp_idx else np.nan,
                    "MRR": float(mr.mean()),
                    "nDCG@5": float(nd.mean()),
                    "R@5": float(r5.mean()),
                    "SG_FSR": float(fsr.mean()),
                    "pos_ratio": round(pos_tot / tot_reg, 4) if mkind == "dc3wd" else np.nan,
                    "bnd_ratio": round(bnd_tot / tot_reg, 4) if mkind == "dc3wd" else np.nan,
                    "neg_ratio": round(neg_tot / tot_reg, 4) if mkind == "dc3wd" else np.nan,
                    "avg_ms": round(avg_ms, 4),
                }
            )

    # Paired Bootstrap 95% CIs (decisive head-to-head + vs static + depth reversal)
    boot: dict[str, Any] = {}
    head_to_head_pairs = [
        # Decisive Gate: D-C3WD vs Fair Title Baselines
        ("DC3WD_a030", "Direct_Insert"),
        ("DC3WD_a030", "RRF_TitleBonus_a030"),
        ("DC3WD_a030", "RRF_TitleBonus_a050"),
        ("DC3WD_a030", "RRF_TitleBonus_a100"),
        ("DC3WD_a030", "RRF_FixedBonus_1list"),
        ("DC3WD_a030", "RRF_FixedBonus_2list"),
        ("DC3WD_a050", "Direct_Insert"),
        ("DC3WD_a050", "RRF_TitleBonus_a050"),
        ("DC3WD_a100", "Direct_Insert"),
        ("DC3WD_a100", "RRF_TitleBonus_a100"),
        ("DC3WD_Bound_a0", "Direct_Insert"),
        ("DC3WD_Bound_a0", "RRF_TitleBonus_a030"),
        ("DC3WD_Bound_a0", "RRF_FixedBonus_1list"),
        # Title baselines vs Static baselines
        ("DC3WD_a030", "RRF_k60"),
        ("DC3WD_a030", "NEST_k0"),
        ("DC3WD_Bound_a0", "RRF_k60"),
        ("Direct_Insert", "RRF_k60"),
        ("RRF_TitleBonus_a030", "RRF_k60"),
        ("RRF_TitleBonus_a100", "RRF_k60"),
        # Depth reversal per depth: Mean-RRF vs RRF, NEST vs Sum-MRR
        ("Mean_RRF_k60", "RRF_k60"),
        ("NEST_k0", "Sum_MRR_k0"),
        ("NEST_k0", "RRF_k60"),
    ]

    # Batch-compute ALL paired Bootstrap 95% CIs at once (>100x faster on n=12,576)
    diff_jobs: dict[tuple[str, str], np.ndarray] = {}
    for k_tag, _ in k_grid:
        for cand, base in head_to_head_pairs:
            bkey = f"{k_tag}__{cand}_vs_{base}"
            diff_jobs[(bkey, "AllR5")] = per_q_allr5[(k_tag, cand)] - per_q_allr5[(k_tag, base)]
            diff_jobs[(bkey, "MRR")] = per_q_mrr[(k_tag, cand)] - per_q_mrr[(k_tag, base)]
            diff_jobs[(bkey, "nDCG5")] = per_q_ndcg5[(k_tag, cand)] - per_q_ndcg5[(k_tag, base)]
        if ("Kl_all", "B02_Dense") in per_q_allr5:
            for cand in ["DC3WD_a030", "DC3WD_a100", "Direct_Insert", "RRF_TitleBonus_a030", "RRF_TitleBonus_a100"]:
                bkey = f"{k_tag}__{cand}_vs_B02_Dense"
                diff_jobs[(bkey, "AllR5")] = per_q_allr5[(k_tag, cand)] - per_q_allr5[("Kl_all", "B02_Dense")]
                diff_jobs[(bkey, "MRR")] = per_q_mrr[(k_tag, cand)] - per_q_mrr[("Kl_all", "B02_Dense")]

    k_tags_present = {kt for kt, _ in k_grid}
    if "Kl_5" in k_tags_present and "Kl_7" in k_tags_present:
        diff_jobs[("__depth_rev__", "interaction_Kl7_minus_Kl5__k60")] = (
            (per_q_allr5[("Kl_7", "Mean_RRF_k60")] - per_q_allr5[("Kl_7", "RRF_k60")])
            - (per_q_allr5[("Kl_5", "Mean_RRF_k60")] - per_q_allr5[("Kl_5", "RRF_k60")])
        )
        diff_jobs[("__depth_rev__", "interaction_Kl7_minus_Kl5__k0")] = (
            (per_q_allr5[("Kl_7", "NEST_k0")] - per_q_allr5[("Kl_7", "Sum_MRR_k0")])
            - (per_q_allr5[("Kl_5", "NEST_k0")] - per_q_allr5[("Kl_5", "Sum_MRR_k0")])
        )

    batch_ci = paired_bootstrap_ci_batch(diff_jobs, n_resamples=n_bootstrap, seed=seed)
    boot: dict[str, Any] = {}
    depth_reversal: dict[str, Any] = {}
    for (bkey, metric), ci_val in batch_ci.items():
        if bkey == "__depth_rev__":
            depth_reversal[metric] = ci_val
        else:
            boot.setdefault(bkey, {})[metric] = ci_val

    for kt in sorted(k_tags_present):
        depth_reversal[f"{kt}__MeanRRF_minus_RRF"] = boot[f"{kt}__Mean_RRF_k60_vs_RRF_k60"]["AllR5"]
        depth_reversal[f"{kt}__NEST_minus_SumMRR"] = boot[f"{kt}__NEST_k0_vs_Sum_MRR_k0"]["AllR5"]

    df_metrics = pd.DataFrame(rows) if pd is not None else rows
    df_mentions = pd.DataFrame(mention_diag_rows) if pd is not None else mention_diag_rows

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if pd is not None:
            df_metrics.to_csv(out_path / f"phase1_{benchmark_tag}_metrics.csv", index=False)
            df_mentions.to_csv(out_path / f"phase1_{benchmark_tag}_mention_diag.csv", index=False)
        else:
            for fname, rlist in [
                (f"phase1_{benchmark_tag}_metrics.csv", rows),
                (f"phase1_{benchmark_tag}_mention_diag.csv", mention_diag_rows),
            ]:
                if rlist:
                    with (out_path / fname).open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
                        w.writeheader()
                        w.writerows(rlist)
        (out_path / f"phase1_{benchmark_tag}_bootstrap_ci.json").write_text(
            json.dumps(boot, indent=2), encoding="utf-8"
        )
        (out_path / f"phase1_{benchmark_tag}_depth_reversal.json").write_text(
            json.dumps(depth_reversal, indent=2), encoding="utf-8"
        )

    return {
        "metrics": df_metrics,
        "mention_diag": df_mentions,
        "bootstrap_ci": boot,
        "depth_reversal": depth_reversal,
    }
