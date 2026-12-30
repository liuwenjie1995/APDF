"""Replay the archived experiments from the repository root."""
import argparse
import csv
import math
from pathlib import Path
from compact import grid
from engine import evaluate_phase1_suite, load_raw_ranking_cache


def replay(path, draws):
    tag = path.name.removesuffix(".jsonl.gz")
    rows = load_raw_ranking_cache(path)
    if len(rows) != int(tag.split("_")[-1]):
        raise ValueError(f"Unexpected record count for {tag}")
    evaluate_phase1_suite(tag, rows, grid(tag), "replayed", n_bootstrap=draws, seed=42)

    def read(folder):
        with (Path(folder) / f"phase1_{tag}_metrics.csv").open(encoding="utf-8-sig") as f:
            return {(r["setting"], r["method"]): r for r in csv.DictReader(f)}

    expected, actual = read("results"), read("replayed")
    if expected.keys() != actual.keys():
        raise ValueError(f"Method or depth mismatch for {tag}")
    for key, ref in expected.items():
        for metric in ("AllR@5", "MRR", "nDCG@5", "R@5", "SG_FSR"):
            if not math.isclose(float(ref[metric]), float(actual[key][metric]), abs_tol=1e-10):
                raise ValueError((tag, key, metric, ref[metric], actual[key][metric]))
    print(tag, len(rows), len(expected), "rows verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    for path in args.files or sorted(Path("cache").glob("*.jsonl.gz")):
        replay(path, args.draws)
