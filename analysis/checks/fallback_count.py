"""Fallback flag counts per subset label and dataset (reconciles the interim 2,280 vs v2 1,840).

Usage:  python analysis/checks/fallback_count.py <repo root>
"""
import collections
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
n, fb, ds, per_ds = collections.Counter(), collections.Counter(), collections.defaultdict(set), collections.Counter()
for f in (root / "results_full").glob("[0-9]*/subsets/*.json"):
    v = json.loads(f.read_text()).get("fallback")
    if v is None:
        continue
    v = v if isinstance(v, list) else [v]
    lab = re.sub(r"_r\d+_f\d+$", "", f.stem)
    n[lab] += len(v); fb[lab] += sum(bool(t) for t in v); ds[lab].add(f.parts[-3])
    if lab == "cs_svf":
        per_ds[f.parts[-3]] += len(v)
for k in sorted(n):
    print(f"{k}: {fb[k]} of {n[k]} flags, {len(ds[k])} datasets")
print("cs_svf flags per dataset:", dict(sorted(per_ds.items())))
