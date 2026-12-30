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

This release contains the fusion algorithm and tests only. Retrieval,
benchmark data, ranking caches and experimental evaluation pipelines
are outside its scope.
