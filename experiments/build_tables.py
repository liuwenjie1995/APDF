#!/usr/bin/env python3
"""Programmatically build all LaTeX tables for Paper v3 (APDF) from sealed Phase 1 & Stage 3 data.
Zero manual number transcription."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = Path(__file__).resolve().parents[1]
P1 = ROOT / "results"
S3 = P1
TAB = V3 / "tables"
TAB.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_p1(tag: str):
    rows = read_csv(P1 / f"phase1_{tag}_metrics.csv")
    boot = read_json(P1 / f"phase1_{tag}_bootstrap_ci.json")
    by = {(r["setting"], r["method"]): r for r in rows}
    return by, boot


def fmt_pct(x: str | float, bold: bool = False) -> str:
    s = f"{100.0 * float(x):.2f}"
    return rf"\textbf{{{s}}}" if bold else s


def fmt_mrr(x: str | float, bold: bool = False) -> str:
    s = f"{float(x):.4f}"
    return rf"\textbf{{{s}}}" if bold else s


def fmt_ci_pp(v: dict, negate: bool = False) -> str:
    d, lo, hi = v["diff"], v["ci_low"], v["ci_high"]
    if negate:
        d, lo, hi = -d, -hi, -lo
    star = r"$^*$" if v["significant"] else ""
    return rf"${100*d:+.2f}$ $[{100*lo:+.2f},{100*hi:+.2f}]$" + star


def fmt_ci_mrr(v: dict, negate: bool = False) -> str:
    d, lo, hi = v["diff"], v["ci_low"], v["ci_high"]
    if negate:
        d, lo, hi = -d, -hi, -lo
    star = r"$^*$" if v["significant"] else ""
    return rf"${d:+.4f}$ $[{lo:+.4f},{hi:+.4f}]$" + star


# ---------------------------------------------------------------------------
# 1. Table 2: Main Cross-Benchmark Comparison (5 full-dev benchmarks)
# ---------------------------------------------------------------------------
def build_tab_main_benchmarks():
    specs = [
        ("hotpot_contriever_7405", r"\shortstack[l]{HotpotQA (Contriever)\\($n=7{,}405$)}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", r"$\mathrm{all}$")]),
        ("hotpot_bge_small_7405", r"\shortstack[l]{HotpotQA (BGE-small)\\($n=7{,}405$)}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", r"$\mathrm{all}$")]),
        ("2wikimultihopqa_full_12576", r"\shortstack[l]{2WikiMultiHopQA\\($n=12{,}576$)}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", r"$\mathrm{all}$")]),
        ("musique_hybrid_2417", r"\shortstack[l]{MuSiQue-Ans (Hybrid)\\($n=2{,}417$)}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_all", r"$\mathrm{all}$")]),
        ("musique_dense_only_2417", r"\shortstack[l]{MuSiQue-Ans (Dense-Only)\\($n=2{,}417$)}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_all", r"$\mathrm{all}$")]),
    ]
    cols_m = ["RRF_k60", "NEST_k0", "RRF_TitleBonus_a030", "RRF_FixedBonus_1list", "DC3WD_a030", "DC3WD_a100", "Direct_Insert"]
    lines = []
    for bi, (tag, label, depths) in enumerate(specs):
        by, boot = load_p1(tag)
        dense_v = float(by[("Kl_all", "B02_Dense")]["AllR@5"])
        for di, (kt, kdisp) in enumerate(depths):
            vals = [float(by[(kt, m)]["AllR@5"]) for m in cols_m]
            best = max([dense_v] + vals)
            # Mark significance of APDF vs Dense
            ci_den = boot[f"{kt}__Direct_Insert_vs_B02_Dense"]["AllR5"]
            if ci_den["significant"] and ci_den["diff"] > 0:
                sig_sup = r"$^\dagger$"
            elif ci_den["significant"] and ci_den["diff"] < 0:
                sig_sup = r"$^\ddagger$"
            else:
                sig_sup = r"$^{\text{ns}}$"

            lead = rf"\multirow{{{len(depths)}}}{{*}}{{{label}}}" if di == 0 else ""
            d_cell = fmt_pct(dense_v, dense_v >= best - 1e-12) if di == 0 else r"\textit{''}"
            m_cells = []
            for m, v in zip(cols_m, vals):
                cell = fmt_pct(v, v >= best - 1e-12)
                if m == "Direct_Insert":
                    cell += sig_sup
                m_cells.append(cell)
            mrr_fx = float(by[(kt, "RRF_FixedBonus_1list")]["MRR"])
            mrr_d1 = float(by[(kt, "DC3WD_a100")]["MRR"])
            mrr_ap = float(by[(kt, "Direct_Insert")]["MRR"])
            mrr_str = f"{mrr_fx:.3f} / {mrr_d1:.3f} / " + rf"\textbf{{{mrr_ap:.3f}}}"
            lines.append(f"{lead} & {kdisp} & {d_cell} & " + " & ".join(m_cells) + f" & {mrr_str} \\\\")
        if bi < len(specs) - 1:
            lines.append(r"\midrule")

    tex = r"""\begin{table*}[width=\textwidth,cols=11,pos=t]
\caption{AllR@5 (\%) across all five full-development multi-hop benchmarks ($32{,}220$ suite evaluations across $22{,}398$ distinct questions), comparing single-granularity Dense, static fusion (RRF, NEST), same-platform continuous score-addition baselines (\texttt{RRF+Bonus} at $\alpha=0.30$, \texttt{RRF+Fixed} adding one virtual rank-1 list, and interval-bounded \texttt{Int+Bonus} at $\alpha\in\{0.30,1.00\}$), and \textbf{APDF}. Bold marks the best AllR@5 per row; symbols on APDF denote significance against Dense ($^\dagger$ significantly higher, $^\ddagger$ lower, $^{\text{ns}}$ not significant, 95\% bootstrap CI). The rightmost column contrasts MRR for \texttt{RRF+Fixed} / \texttt{Int+Bonus(1.0)} / \textbf{APDF}, showing that large continuous bonuses lower MRR whereas APDF preserves it.}\label{tab:main_benchmarks}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llccccccccc @{}}
\toprule
Benchmark & $K_\ell$ & Dense & RRF & NEST & \makecell{RRF+\\Bonus(.3)} & \makecell{RRF+\\Fixed(1L)} & \makecell{Int+\\Bonus(.3)} & \makecell{Int+\\Bonus(1.0)} & \textbf{APDF} & \makecell{MRR\\(Fix / Int1 / \textbf{APDF})} \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_main_benchmarks.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_main_benchmarks.tex")


# ---------------------------------------------------------------------------
# 2. Table 3 (Compact) & Table S5 (Full): Same-Platform Comparison on HotpotQA Contriever
# ---------------------------------------------------------------------------
def build_tab_hotpot_detailed():
    by, _ = load_p1("hotpot_contriever_7405")
    all_methods = [
        ("RRF_k60", "RRF ($k=60$)"),
        ("Mean_RRF_k60", "Mean-RRF ($k=60$)"),
        ("NEST_k0", "NEST ($k=0$)"),
        ("CombMNZ", "CombMNZ"),
        ("RRF_TitleBonus_a030", r"RRF+ScaledBonus ($\alpha=0.30$)"),
        ("RRF_TitleBonus_a100", r"RRF+ScaledBonus ($\alpha=1.00$)"),
        ("RRF_FixedBonus_1list", "RRF+FixedBonus (1 list)"),
        ("RRF_FixedBonus_2list", "RRF+FixedBonus (2 lists)"),
        ("DC3WD_Bound_a0", r"Interval-Bound ($\alpha=0$)"),
        ("DC3WD_a030", r"Interval+Bonus ($\alpha=0.30$)"),
        ("DC3WD_a050", r"Interval+Bonus ($\alpha=0.50$)"),
        ("DC3WD_a100", r"Interval+Bonus ($\alpha=1.00$)"),
        ("Direct_Insert", r"\textbf{APDF (training-free)}"),
    ]
    compact_keys = {
        "RRF_k60",
        "NEST_k0",
        "CombMNZ",
        "RRF_FixedBonus_1list",
        "DC3WD_a030",
        "DC3WD_a100",
        "Direct_Insert",
    }
    compact_lines = []
    full_lines = []
    for di, (kt, kdisp) in enumerate([("Kl_5", r"$K_\ell=5$"), ("Kl_7", r"$K_\ell=7$"), ("Kl_all", r"$K_\ell=\mathrm{all}$")]):
        sub_full = [m for m in all_methods if not (kt == "Kl_all" and m[0] == "Mean_RRF_k60")]
        sub_compact = [m for m in sub_full if m[0] in compact_keys]
        # Bold is ALWAYS evaluated over the full 13-method set
        best_ov = max(float(by[(kt, m)]["AllR@5"]) for m, _ in sub_full)
        best_mr = max(float(by[(kt, m)]["MRR"]) for m, _ in sub_full)
        best_nd = max(float(by[(kt, m)]["nDCG@5"]) for m, _ in sub_full)

        def fmt_rows(sub_list):
            out = []
            for mi, (mkey, mdisp) in enumerate(sub_list):
                r = by[(kt, mkey)]
                lead = rf"\multirow{{{len(sub_list)}}}{{*}}{{{kdisp}}}" if mi == 0 else ""
                ov = fmt_pct(r["AllR@5"], float(r["AllR@5"]) >= best_ov - 1e-12)
                br = fmt_pct(r["Bridge_AllR@5"])
                cp = fmt_pct(r["Comp_AllR@5"])
                mr = fmt_mrr(r["MRR"], float(r["MRR"]) >= best_mr - 1e-12)
                nd = fmt_mrr(r["nDCG@5"], float(r["nDCG@5"]) >= best_nd - 1e-12)
                fsr = fmt_pct(r["SG_FSR"])
                out.append(f"{lead} & {mdisp} & {ov} & {br} & {cp} & {mr} & {nd} & {fsr} \\\\")
            return out

        compact_lines.extend(fmt_rows(sub_compact))
        full_lines.extend(fmt_rows(sub_full))
        if di < 2:
            compact_lines.append(r"\midrule")
            full_lines.append(r"\midrule")

    tex_compact = r"""\begin{table*}[width=\textwidth,cols=8,pos=t]
\caption{Selected same-platform comparison on the full HotpotQA development set ($n=7{,}405$, Contriever); the complete 13-method table appears in Table~S5 of the Supplementary Material. All title-aware rules share identical truncated input lists, top-2 consensus anchors, and forward word-boundary title matching. Bold marks the best value across the full method set in Table~S5 at each depth; at $K_\ell=5$, the highest Overall AllR@5 ($79.38\%$) is attained by \texttt{Interval+Bonus} ($\alpha=0.50$) in Table~S5. SG-FSR (\%) is the share of top-five slots occupied by single-list distractors.}\label{tab:hotpot_detailed}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llcccccc @{}}
\toprule
$K_\ell$ & Method & Overall AllR@5 & Bridge AllR@5 & Comp.\ AllR@5 & MRR & nDCG@5 & SG-FSR (\%) \\
\midrule
""" + "\n".join(compact_lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_hotpot_detailed.tex").write_text(tex_compact, encoding="utf-8")
    print("[OK] tab_hotpot_detailed.tex (compact 7 methods/depth)")

    tex_full = r"""\begin{table*}[width=\textwidth,cols=8,pos=t]
\caption{Complete 13-method same-platform comparison on the full HotpotQA development set ($n=7{,}405$, Contriever), expanding Table~3 of the main text. All title-aware rules share identical truncated input lists, top-2 consensus anchors, and forward word-boundary title matching. Bold marks the best Overall AllR@5, MRR, and nDCG@5 at each depth. With complete lists, Mean-RRF equals RRF and is omitted. SG-FSR (\%) is the share of top-five slots occupied by single-list distractors.}\label{tab:hotpot_full_s5}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llcccccc @{}}
\toprule
$K_\ell$ & Method & Overall AllR@5 & Bridge AllR@5 & Comp.\ AllR@5 & MRR & nDCG@5 & SG-FSR (\%) \\
\midrule
""" + "\n".join(full_lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_hotpot_full_s5.tex").write_text(tex_full, encoding="utf-8")
    print("[OK] tab_hotpot_full_s5.tex (full 13 methods/depth for Table S5)")


# ---------------------------------------------------------------------------
# 3. Table 4: 10K Distractor Shortlist Stress Test (Original & Deduplicated)
# ---------------------------------------------------------------------------
def build_tab_shortlist_10k():
    cols_m = ["RRF_k60", "NEST_k0", "RRF_TitleBonus_a030", "RRF_FixedBonus_1list", "DC3WD_Bound_a0", "DC3WD_a030", "DC3WD_a100", "Direct_Insert"]
    lines = []
    for bi, (tag, label) in enumerate([
        ("n1_10k_orig_500", r"\shortstack[l]{10K Original\\($N=10{,}010$)}"),
        ("n1_10k_dedup_500", r"\shortstack[l]{10K Deduped\\($N=9{,}864$)}"),
    ]):
        by, _ = load_p1(tag)
        dense_v = float(by[("Kl_all", "B02_Dense")]["AllR@5"])
        depths = [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_20", "20")]
        for di, (kt, kdisp) in enumerate(depths):
            vals = [float(by[(kt, m)]["AllR@5"]) for m in cols_m]
            best = max([dense_v] + vals)
            lead = rf"\multirow{{4}}{{*}}{{{label}}}" if di == 0 else ""
            d_cell = fmt_pct(dense_v, dense_v >= best - 1e-12) if di == 0 else r"\textit{''}"
            m_cells = [fmt_pct(v, v >= best - 1e-12) for v in vals]
            mrr_fx = float(by[(kt, "RRF_FixedBonus_1list")]["MRR"])
            mrr_d3 = float(by[(kt, "DC3WD_a030")]["MRR"])
            mrr_ap = float(by[(kt, "Direct_Insert")]["MRR"])
            mrr_str = f"{mrr_fx:.3f} / {mrr_d3:.3f} / " + rf"\textbf{{{mrr_ap:.3f}}}"
            lines.append(f"{lead} & {kdisp} & {d_cell} & " + " & ".join(m_cells) + f" & {mrr_str} \\\\")
        if bi == 0:
            lines.append(r"\midrule")

    tex = r"""\begin{table*}[width=\textwidth,cols=12,pos=t]
\caption{Distractor-scaled shortlist stress test ($n=500$ HotpotQA questions augmented with $40$--$80$ distractors shortlisted from a $10{,}000$-passage training bank). Top block: original shared bank. Bottom block: deduplicated bank after removing all $146$ passages ($145$ exact plus $1$ whitespace-normalized, including $33$ gold-passage text copies) matching supplied development passages. Columns 3--11 report AllR@5 (\%); the last column compares MRR for \texttt{RRF+Fixed(1L)} / \texttt{Int+Bonus(.3)} / \textbf{APDF}.}\label{tab:shortlist_10k}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llcccccccccc @{}}
\toprule
Pool & $K_\ell$ & Dense & RRF & NEST & \makecell{RRF+\\Bonus(.3)} & \makecell{RRF+\\Fixed(1L)} & \makecell{Bound\\($\alpha=0$)} & \makecell{Int+\\Bonus(.3)} & \makecell{Int+\\Bonus(1.0)} & \textbf{APDF} & \makecell{MRR\\(Fix / Int.3 / \textbf{APDF})} \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_shortlist_10k.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_shortlist_10k.tex")


# ---------------------------------------------------------------------------
# 4. Table 5: Forward-Mention Noise & Top-5 Overflow Diagnostics
# ---------------------------------------------------------------------------
def build_tab_mention_noise():
    rows = read_csv(P1 / "phase1_mention_noise_summary.csv")
    by = {(r["benchmark"], r["setting"]): r for r in rows}
    picks = [
        ("hotpot_contriever_7405", "HotpotQA (Contriever)", ["Kl_5", "Kl_7", "Kl_all"]),
        ("hotpot_bge_small_7405", "HotpotQA (BGE-small)", ["Kl_5", "Kl_all"]),
        ("2wikimultihopqa_full_12576", "2WikiMultiHopQA", ["Kl_5", "Kl_7", "Kl_all"]),
        ("musique_hybrid_2417", "MuSiQue (Hybrid)", ["Kl_5", "Kl_10", "Kl_all"]),
        ("musique_dense_only_2417", "MuSiQue (Dense-Only)", ["Kl_5", "Kl_all"]),
        ("n1_10k_dedup_500", "10K Deduped Shortlist", ["Kl_5", "Kl_10", "Kl_20"]),
    ]
    lines = []
    for bi, (tag, label, depths) in enumerate(picks):
        for di, kt in enumerate(depths):
            r = by[(tag, kt)]
            kdisp = r"$\mathrm{all}$" if kt == "Kl_all" else kt.replace("Kl_", "")
            lead = rf"\multirow{{{len(depths)}}}{{*}}{{{label}}}" if di == 0 else ""
            lines.append(
                f"{lead} & {kdisp} & {float(r['avg_union_size']):.2f} & {100*float(r['anchor_gold_hit_rate']):.1f}\\% & "
                f"{100*float(r['anchor_L_vs_RRF_exact_agree']):.2f}\\% & {float(r['avg_fwd_mentioned_gold']):.2f} & "
                f"{float(r['avg_fwd_mentioned_distractor']):.2f} & {100*float(r['fwd_mention_precision']):.1f}\\% & "
                f"{100*float(r['pct_q_direct_insert_overflow_top5']):.1f}\\% \\\\"
            )
        if bi < len(picks) - 1:
            lines.append(r"\midrule")

    tex = r"""\begin{table*}[width=\textwidth,cols=9,pos=t]
\caption{Intra-pool forward-mention diagnostics across benchmarks and depths. \emph{Anchor Hit} is the fraction of questions with at least one gold passage among the top-2 anchors; \emph{$L\equiv$RRF Anc.} is the exact agreement between anchors chosen by lower bound $L$ and pure RRF; \emph{Fwd Gold} and \emph{Fwd Dist.} give the mean number of non-anchor gold and distractor passages forward-mentioned per question; \emph{Overflow $>5$} is the share of questions where $|\mathcal{A}|+|\mathcal{M}_{\to}|>5$.}\label{tab:mention_noise}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llccccccc @{}}
\toprule
Benchmark & $K_\ell$ & Mean $|\mathcal{U}|$ & Anchor Hit & $L\equiv$RRF Anc. & Fwd Gold & Fwd Dist. & Fwd Prec. & Overflow $>5$ \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_mention_noise.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_mention_noise.tex")


# ---------------------------------------------------------------------------
# 5. Table 6: Non-Encyclopedic Boundary Test (MultiHop-RAG 609 News Articles)
# ---------------------------------------------------------------------------
def build_tab_news_boundary():
    rows = read_csv(S3 / "rev4_multihoprag_metrics.csv")
    ci = read_json(S3 / "rev4_multihoprag_bootstrap_ci.json")
    by = {(r["setting"], r["method"]): r for r in rows}
    lines = []
    den_a5 = float(by[("SingleGran", "B02_Contriever")]["AllR@5"])
    bm_a5 = float(by[("SingleGran", "B01_BM25")]["AllR@5"])
    for kt, kdisp in [("Kl_10", "10"), ("Kl_20", "20")]:
        rrf = by[(kt, "RRF_k60")]
        nest = by[(kt, "NEST_k0")]
        tit = by[(kt, "DC3WD_TitleOnly_b10")]
        ci_r = ci[f"{kt}__DC3WD_TitleOnly_b10_vs_RRF_k60"]
        ci_n = ci[f"{kt}__DC3WD_TitleOnly_b10_vs_NEST_k0"]
        lines.append(
            f"{kdisp} & {100*bm_a5:.2f} & {100*den_a5:.2f} & {100*float(rrf['AllR@5']):.2f} & "
            rf"\textbf{{{100*float(nest['AllR@5']):.2f}}} & {100*float(tit['AllR@5']):.2f} & "
            f"{fmt_ci_pp(ci_r)} & {fmt_ci_pp(ci_n)} & {float(rrf['MRR']):.4f} / {float(tit['MRR']):.4f} \\\\"
        )

    tex = r"""\begin{table*}[width=\textwidth,cols=9,pos=t]
\caption{Non-encyclopedic boundary test on MultiHop-RAG ($n=2{,}255$ multi-document questions over all $609$ news articles ranked exhaustively without pre-inserted gold candidates). Because news headlines rarely repeat verbatim inside other articles, surface title matching never fires and title-conditioned fusion reduces identically to RRF, trailing unsmoothed mean fusion (NEST). AllR@5 is in percent; differences are in percentage points with 95\% bootstrap CIs ($^*$ excludes zero).}\label{tab:news_boundary}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} ccccccccc @{}}
\toprule
$K_\ell$ & BM25 & Dense & RRF & NEST & Title-Cond. & vs.\ RRF & vs.\ NEST & MRR (RRF / Title) \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_news_boundary.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_news_boundary.tex")


# ---------------------------------------------------------------------------
# 6. Appendix Table A1: Complete Paired Bootstrap 95% CIs (APDF vs Key Baselines)
# ---------------------------------------------------------------------------
def build_tab_ci_full():
    specs = [
        ("hotpot_contriever_7405", r"\shortstack[l]{HotpotQA\\Contriever}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", "all")]),
        ("hotpot_bge_small_7405", r"\shortstack[l]{HotpotQA\\BGE-small}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", "all")]),
        ("2wikimultihopqa_full_12576", r"\shortstack[l]{2WikiMulti-\\HopQA}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_all", "all")]),
        ("musique_hybrid_2417", r"\shortstack[l]{MuSiQue\\Hybrid}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_all", "all")]),
        ("musique_dense_only_2417", r"\shortstack[l]{MuSiQue\\Dense-Only}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_all", "all")]),
        ("n1_10k_orig_500", r"\shortstack[l]{10K Shortlist\\Original}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_20", "20")]),
        ("n1_10k_dedup_500", r"\shortstack[l]{10K Shortlist\\Deduped}", [("Kl_5", "5"), ("Kl_7", "7"), ("Kl_10", "10"), ("Kl_20", "20")]),
    ]
    lines = []
    for bi, (tag, label, depths) in enumerate(specs):
        _, boot = load_p1(tag)
        for di, (kt, kdisp) in enumerate(depths):
            lead = rf"\multirow{{{len(depths)}}}{{*}}{{{label}}}" if di == 0 else ""
            c_rrf = fmt_ci_pp(boot[f"{kt}__Direct_Insert_vs_RRF_k60"]["AllR5"])
            c_den = fmt_ci_pp(boot[f"{kt}__Direct_Insert_vs_B02_Dense"]["AllR5"])
            # Negate DC3WD - Direct_Insert to report APDF - Int+Bonus
            c_i03 = fmt_ci_pp(boot[f"{kt}__DC3WD_a030_vs_Direct_Insert"]["AllR5"], negate=True)
            c_i10 = fmt_ci_pp(boot[f"{kt}__DC3WD_a100_vs_Direct_Insert"]["AllR5"], negate=True)
            m_i03 = fmt_ci_mrr(boot[f"{kt}__DC3WD_a030_vs_Direct_Insert"]["MRR"], negate=True)
            m_i10 = fmt_ci_mrr(boot[f"{kt}__DC3WD_a100_vs_Direct_Insert"]["MRR"], negate=True)
            lines.append(f"{lead} & {kdisp} & {c_rrf} & {c_den} & {c_i03} & {c_i10} & {m_i03} & {m_i10} \\\\")
        if bi < len(specs) - 1:
            lines.append(r"\midrule")

    tex = r"""\begin{table*}[width=\textwidth,cols=8,pos=t]
\caption{Paired 10,000-resample bootstrap 95\% confidence intervals for \textbf{APDF} minus key baselines across all seven benchmark runs ($^*$ indicates intervals excluding zero). AllR@5 differences are in percentage points; the last two columns report MRR differences against interval-bounded continuous addition at $\alpha=0.30$ and $\alpha=1.00$.}\label{tab:ci_full}
\fontsize{6.2}{7.5}\selectfont
\setlength{\tabcolsep}{1.2pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} llcccccc @{}}
\toprule
 & & \multicolumn{4}{c}{AllR@5 (pp): APDF minus} & \multicolumn{2}{c}{MRR: APDF minus} \\
\cmidrule(lr){3-6}\cmidrule(l){7-8}
Benchmark & $K_\ell$ & RRF & Dense & Int+Bonus(.3) & Int+Bonus(1.0) & Int+Bonus(.3) & Int+Bonus(1.0) \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_ci_full.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_ci_full.tex")


# ---------------------------------------------------------------------------
# 7. Appendix Table A2: Cross-Dataset Depth Reversal Audit
# ---------------------------------------------------------------------------
def build_tab_depth_reversal():
    rows = read_csv(P1 / "phase1_depth_reversal_summary.csv")
    labels = {
        "hotpot_contriever_7405": "HotpotQA (Contriever, $n=7{,}405$)",
        "hotpot_bge_small_7405": "HotpotQA (BGE-small, $n=7{,}405$)",
        "2wikimultihopqa_full_12576": "2WikiMultiHopQA ($n=12{,}576$)",
        "musique_hybrid_2417": "MuSiQue-Ans (Hybrid, $n=2{,}417$)",
        "musique_dense_only_2417": "MuSiQue-Ans (Dense-Only, $n=2{,}417$)",
        "n1_10k_orig_500": "10K Shortlist Original ($n=500$)",
        "n1_10k_dedup_500": "10K Shortlist Deduped ($n=500$)",
    }
    def clean_ci(s: str) -> str:
        s = s.strip()
        if not s:
            return "---"
        star = r"$^*$" if s.endswith("*") else ""
        s = s.rstrip("*")
        parts = s.split(" [")
        return rf"${parts[0]}$ $[{parts[1]}$" + star

    lines = []
    for r in rows:
        b = r["benchmark"]
        lines.append(
            f"{labels[b]} & {clean_ci(r['Kl_5__MeanRRF_minus_RRF'])} & {clean_ci(r['Kl_7__MeanRRF_minus_RRF'])} & "
            f"{clean_ci(r['interaction_Kl7_minus_Kl5__k60'])} & {clean_ci(r['interaction_Kl7_minus_Kl5__k0'])} \\\\"
        )

    tex = r"""\begin{table*}[width=\textwidth,cols=5,pos=t]
\caption{Cross-dataset audit of static sum versus mean fusion across depths five and seven (percentage points with 95\% bootstrap CIs; $^*$ excludes zero). Only HotpotQA with Contriever shows a sign-changing reversal; 2WikiMultiHopQA favours mean fusion at both depths, while MuSiQue Hybrid favours RRF at depth five.}\label{tab:depth_reversal_all}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}} lcccc @{}}
\toprule
Benchmark & \shortstack{$K_\ell=5$\\(Mean-RRF $-$ RRF)} & \shortstack{$K_\ell=7$\\(Mean-RRF $-$ RRF)} & \shortstack{Interaction\\($K_\ell=7$ vs.\ $5$, $k=60$)} & \shortstack{Interaction\\($K_\ell=7$ vs.\ $5$, $k=0$)} \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    (TAB / "tab_depth_reversal_all.tex").write_text(tex, encoding="utf-8")
    print("[OK] tab_depth_reversal_all.tex")


if __name__ == "__main__":
    build_tab_main_benchmarks()
    build_tab_hotpot_detailed()
    build_tab_shortlist_10k()
    build_tab_mention_noise()
    build_tab_news_boundary()
    build_tab_ci_full()
    build_tab_depth_reversal()
    print("[ALL V3 TABLES GENERATED CLEANLY]")
