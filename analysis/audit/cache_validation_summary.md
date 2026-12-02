# Subset-cache validation (audit items 7 and 11)

Built 2026-11-16T20:40:42+00:00 at git 156fb0d (dirty: True).

- Cache files: 7669 across 22 datasets and 39 labels.
- Cache files whose subset differs from at least one ok result row: 0.
- Cache files with a stored seed: 7669; seed differs from the split seed: 0.
- Cache files with no result rows: 0.
- (label, fold) groups with ok rows but no cache file: 0 (selectors written by scripts that do not cache, e.g. `all`).

Hashes of data, splits, code, caches, result CSVs and analysis outputs are in `audit_manifest.json`;
`build_manifest.py --verify` recomputes them and lists any change.
