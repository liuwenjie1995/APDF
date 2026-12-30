"""Build text-free replay records from the original experiment caches."""
from engine import (build_survival_profiles_from_rankings, compute_censoring_bounds,
                    select_unified_anchors, compute_forward_mentions)


def grid(tag):
    if tag.startswith("n1_"):
        depths = [5, 7, 10, 20]
    else:
        depths = [3, 5, 7] + ([10] if tag.startswith("musique") else []) + [None]
    return [("Kl_all" if d is None else f"Kl_{d}", d) for d in depths]


def compact(record, tag):
    info = record.pop("coarse_info")
    events = record["mentions"] = {}
    for label, depth in grid(tag):
        profiles = build_survival_profiles_from_rankings(record["rankings"], depth)
        if len(profiles) <= 5:
            continue
        n = record["N_corpus"]
        limits = {g: min(depth or n, n) for g in record["rankings"]}
        lower, _, _, meta = compute_censoring_bounds(profiles, limits, n)
        anchors = select_unified_anchors(list(profiles), lower, meta)
        flags = compute_forward_mentions(list(profiles), anchors, info)
        events[label] = [anchors, [p for p in profiles if flags[p]]]
    return record


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from engine import load_raw_ranking_cache, save_raw_ranking_cache

    source = Path(sys.argv[1])
    tag = source.name.removesuffix(".jsonl.gz")
    records = load_raw_ranking_cache(source)
    save_raw_ranking_cache(Path("cache") / source.name, [compact(r, tag) for r in records])
