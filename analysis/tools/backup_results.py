"""Zip a dated snapshot of results/ and results_full/: per-fold CSVs and subsets/ JSON only, no logs.

Usage:  python analysis/tools/backup_results.py <repo root> <output zip>
"""
import sys
import zipfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for top in ("results", "results_full"):
        for f in sorted((root / top).rglob("*")):
            if f.is_file() and f.suffix.lower() in (".csv", ".json"):
                z.write(f, f.relative_to(root).as_posix())
                n += 1
print(f"{n} files -> {out} ({out.stat().st_size / 2**20:.1f} MB)")
