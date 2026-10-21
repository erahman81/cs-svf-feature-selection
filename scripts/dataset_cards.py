"""Download every benchmark dataset, print its card, and write data_meta/.

Usage:  python scripts/dataset_cards.py [--pilot]
Check each card by hand before the pilot: the class counts, dropped classes
and the encoded feature count must match the paper's dataset table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cssvf.datasets import BENCHMARK, clean, dataset_card, load_raw, make_preprocessor, write_metadata  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--cache-dir", default=str(ROOT / "openml_cache"))
    ap.add_argument("--out", default=str(ROOT / "data_meta"))
    args = ap.parse_args()
    records = []
    for spec in [d for d in BENCHMARK if d.pilot or not args.pilot]:
        try:
            X_raw, y_raw, info = load_raw(spec.openml_id, args.cache_dir)
            X, y, report = clean(X_raw, y_raw, spec)
            p_encoded = int(make_preprocessor(X).fit_transform(X).shape[1])
        except Exception as e:  # report and continue; a failed dataset must be fixed by hand
            print(f"FAILED OpenML {spec.openml_id} {spec.name}: {e!r}")
            continue
        print(dataset_card(spec, info, report) + f"\n  encoded p: {p_encoded}\n")
        records.append({"domain": spec.domain, "info": info, "report": report, "p_encoded": p_encoded})
    write_metadata(records, args.out)
    print(f"{len(records)} datasets written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
