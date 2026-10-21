"""Generate and save the fixed outer folds for every benchmark dataset (run once).

Usage:  python scripts/make_splits.py            (all 22)
        python scripts/make_splits.py --pilot    (the five pilot datasets)
Existing split files are never overwritten unless --force is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cssvf.datasets import BENCHMARK, clean, load_raw  # noqa: E402
from cssvf.splits import make_splits, save_splits  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache-dir", default=str(ROOT / "openml_cache"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    args = ap.parse_args()
    for spec in [d for d in BENCHMARK if d.pilot or not args.pilot]:
        path = Path(args.splits_dir) / f"{spec.openml_id}.json"
        if path.exists() and not args.force:
            print(f"keep  {path}")
            continue
        X, y_raw, _ = load_raw(spec.openml_id, args.cache_dir)
        _, y, report = clean(X, y_raw, spec)
        save_splits(make_splits(y, spec.openml_id), spec.openml_id, args.splits_dir)
        print(f"wrote {path}  n={report['n']} K={report['K']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
