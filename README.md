# Anchor-Preserving Directed Fusion (APDF)

APDF combines ranked parent passages from multiple retrieval granularities.
It preserves consensus anchors, promotes remaining passages whose titles
appear in the anchors, then fills the budget by reciprocal rank fusion.

## Quick start

Use Python 3.10+ with the standard library. Run `python -m unittest -v`
from the repository root. This simplified example uses the rankings from
Figure 2 and synthetic passage metadata.

```python
from apdf import apdf

lists = dict(passage="AFBEH", window="ACBDE", sentence="ACGBD")
docs = {p: dict(title=p, text="") for p in "ABCDEFGH"}
docs["A"]["text"] = "The minister was John Gummer."
docs["F"]["title"] = "John Gummer"

ranked = apdf(lists, docs, N=10, K=5)
assert ranked[:5] == ["A", "B", "F", "C", "D"]
```

Each list contains parent IDs in best-first order. Use lists of strings
for multi-character IDs. The first occurrence wins before optional
`depth` truncation. Supply title and text for each candidate and set
`N` to the full parent corpus size. The return value is the entire ranked
union. Slice it at the same budget `K` passed to the function.

When the union fits within K, APDF returns plain RRF order. Otherwise,
up to m=2 anchors appearing in at least two lists are selected by RRF
(k=60) plus 1/(k+N) for each missing list. Within the two remaining
tiers, observed RRF decides the order. Ties favor more lists, better
best rank, then smaller ID.

## Reproduce the retrieval experiments

Run from the repository root with Python 3.10+.

```sh
python -m pip install -r requirements.txt
python experiments/replay.py cache/n1_10k_dedup_500.jsonl.gz --draws 50
python experiments/replay.py
python experiments/build_tables.py
```

The first replay is a quick check. The second runs all seven suites with
10,000 paired bootstrap draws and seed 42. Outputs go to `replayed/`.
The runner compares AllR@5, MRR, nDCG@5, R@5 and SG_FSR against 464
archived rows in `results/`. Runtime varies by machine. The table script
reads the archived CSV and JSON files and writes eight LaTeX files to
`tables/`. The historical method label `Direct_Insert` denotes APDF.

| Cache prefix | Queries per run | List depths |
|---|---:|---|
| hotpot_contriever, hotpot_bge_small | 7,405 | 3, 5, 7, full |
| 2wikimultihopqa_full | 12,576 | 3, 5, 7, full |
| musique_hybrid, musique_dense_only | 2,417 | 3, 5, 7, 10, full |
| n1_10k_orig, n1_10k_dedup | 500 | 5, 7, 10, 20 |

Each gzip JSONL record preserves the query ID, type, gold passage IDs,
corpus size, three ranked lists with scores and the two coarse baselines.
For each depth requiring text matching, `mentions` stores ordered anchor
IDs and forward hits. See `experiments/compact.py` for the transformation.
The engine recomputes the anchors and checks them before using the hits.
These caches support the recorded settings. Changing the anchor rule or
running a new text matcher requires the original benchmark passages.
Verify cache integrity with `sha256sum -c SHA256SUMS` on Linux.

The separate MultiHop-RAG news experiment has archived metrics and
bootstrap results only. The release starts at fusion and excludes upstream
embedding generation, original passage text and reader predictions.

## License and sources

The [MIT license](LICENSE) applies to the project software. Benchmark
materials retain their respective terms. Consult the original sources for
[HotpotQA](https://hotpotqa.github.io/),
[2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop),
[MuSiQue](https://github.com/StonyBrookNLP/musique) and
[MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG).
