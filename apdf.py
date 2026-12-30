"""Anchor-Preserving Directed Fusion for multi-hop retrieval."""
import re
from typing import Any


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
    """APDF: Keep top-m anchors fixed, insert all forward-mentioned non-anchors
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
    # Rank is authoritative. Scores are auxiliary and omit the anchor correction.
    out = []
    for i, p in enumerate(ordered):
        tier = 2.0 if p in anchor_set else (1.0 if b_map[p] > 0.5 else 0.0)
        out.append({"pid": p, "score": tier + s_rrf[p], "rank": i + 1})
    return out

def apdf(rankings, passages, *, N, depth=None, K=5, k=60, m=2):
    """Return the full ordered union of parent IDs. Slice [:K] for retrieval."""
    if K < 1 or k < 0 or m < 0 or N < 1 or (depth is not None and depth < 1):
        raise ValueError("Invalid budget, smoothing, anchor count, corpus size or depth")
    lists = {}
    for granularity, ids in rankings.items():
        unique = list(dict.fromkeys(ids))[:depth]
        lists[granularity] = [(pid, 0.0) for pid in unique]
    profiles = build_survival_profiles_from_rankings(lists, None)
    if len(profiles) > N:
        raise ValueError("Candidate union exceeds corpus size")
    depths = {g: len(rows) for g, rows in lists.items()}
    rows = fuse_direct_insert(profiles, depths, N, passages, K, k, m)
    return [row["pid"] for row in rows]
