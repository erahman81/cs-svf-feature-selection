"""Rule 5 (D-014) report for every benchmark dataset: dropped leakage columns and purity flags.

Usage:  python analysis/tools/leakage_report.py <repo root>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from cssvf.datasets import BENCHMARK, clean, load_raw  # noqa: E402

for spec in BENCHMARK:
    X_raw, y_raw, info = load_raw(spec.openml_id, str(root / "openml_cache"))
    X, y, rep = clean(X_raw, y_raw, spec)
    flags = rep["purity_flags"]
    print(f"{spec.openml_id} {spec.name}: p {info['p_raw']} -> {rep['p']}; "
          f"leakage_dropped {rep['leakage_dropped'] or 'none'}; purity flags on {len(flags)} columns", flush=True)
    for c, hits in list(flags.items())[:12]:
        print(f"    flag {c}: {hits[:3]}")
    if len(flags) > 12:
        print(f"    ... {len(flags) - 12} more flagged columns")
