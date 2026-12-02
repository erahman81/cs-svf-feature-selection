"""Audit items 7 and 11 (Nov 6, 2026): cache metadata, cache validation and a machine-readable
audit manifest. Evaluation only: reads results and code, writes only under analysis/audit/.

run.py reuses a cached subset (results_full/<id>/subsets/<label>_r<r>_f<f>.json) by path alone.
This script records, for every cache file, the hashes of what it was computed from (raw OpenML
data, split file, selector/registry code) and validates it:
  - the cached subset equals selected_union_json / selected_per_class_json in every result row
    of the same label and fold (all classifiers and modes);
  - the cached seed (when stored) equals the split seed;
  - every ok result row has a cache file, and every cache file has result rows.
It also hashes every result CSV, the synthetic CSVs, the tracked analysis outputs and the code.

Usage (repo root first):
    python analysis/audit/build_manifest.py <repo>              build manifest + validation
    python analysis/audit/build_manifest.py <repo> --verify     recompute hashes, compare with the
                                                                stored manifest, exit 1 on change
Outputs: analysis/audit/audit_manifest.json, analysis/audit/cache_validation.csv,
         analysis/audit/cache_validation_summary.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path, base: Path, pattern: str = "*") -> dict:
    return {str(p.relative_to(base)).replace("\\", "/"): sha256(p)
            for p in sorted(root.rglob(pattern)) if p.is_file()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = root / "analysis" / "audit"
    sys.path.insert(0, str(root))
    from cssvf.datasets import BENCHMARK
    from cssvf.splits import load_split

    def git(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=root, text=True).strip()
        except Exception:
            return "unknown"

    code_files = [f for f in git("ls-files").splitlines() if f.endswith((".py", ".ps1", ".txt", ".toml", ".cfg"))]
    code = {f: sha256(root / f) for f in code_files if (root / f).exists()}
    sel_code = sha256(root / "cssvf" / "selectors" / "registry.py")

    data, splits = {}, {}
    for spec in BENCHMARK:
        d = root / "openml_cache" / "org" / "openml" / "www" / "datasets" / str(spec.openml_id)
        data[spec.openml_id] = {p.name: sha256(p) for p in sorted(d.glob("dataset_*.pq"))}
        splits[spec.openml_id] = sha256(root / "splits" / f"{spec.openml_id}.json")

    res = root / "results_full"
    caches, rows_out = {}, []
    pat = re.compile(r"^(?P<label>.+)_r(?P<r>\d+)_f(?P<f>\d+)\.json$")
    for spec in BENCHMARK:
        did = spec.openml_id
        ddir = res / str(did)
        R = pd.concat([pd.read_csv(f) for f in sorted(ddir.glob("*__*.csv"))], ignore_index=True)
        seen = set()
        for cf in sorted((ddir / "subsets").glob("*.json")):
            m = pat.match(cf.name)
            if not m:
                continue
            label, r, f = m["label"], int(m["r"]), int(m["f"])
            seen.add((label, r, f))
            s = json.loads(cf.read_text())
            split_seed = load_split(did, r, f, str(root / "splits"))["seed"]
            per = ({str(k): v for k, v in s["per_class"].items()} if s.get("per_class") else None)
            sub = R[(R.selector == label) & (R["repeat"] == r) & (R.fold == f)]
            ok = sub[sub.status == "ok"]
            mism = 0
            for _, row in ok.iterrows():
                u = json.loads(row["selected_union_json"])
                pc = row.get("selected_per_class_json")
                rp = json.loads(pc) if isinstance(pc, str) and pc.strip() else None
                if u != s["union"] or (per is not None and rp is not None and
                                       {str(k): v for k, v in rp.items()} != per):
                    mism += 1
            rel = str(cf.relative_to(root)).replace("\\", "/")
            meta = dict(sha256=sha256(cf), dataset_id=did, label=label, repeat=r, fold=f,
                        data_sha256=data[did], split_sha256=splits[did], registry_sha256=sel_code,
                        cached_seed=s.get("seed"), split_seed=split_seed, n_union=len(s["union"]))
            caches[rel] = meta
            rows_out.append(dict(cache=rel, dataset_id=did, label=label, repeat=r, fold=f,
                                 result_rows=len(sub), ok_rows=len(ok), rows_mismatching_subset=mism,
                                 seed_ok=(s.get("seed") is None or int(s["seed"]) == int(split_seed)),
                                 seed_stored=s.get("seed") is not None))
        for (label, r, f), g in R[R.status == "ok"].groupby(["selector", "repeat", "fold"]):
            if (label, r, f) not in seen:
                rows_out.append(dict(cache="(none)", dataset_id=did, label=label, repeat=r, fold=f,
                                     result_rows=len(g), ok_rows=len(g), rows_mismatching_subset=0,
                                     seed_ok=True, seed_stored=False, note="ok rows without cache file"))
    V = pd.DataFrame(rows_out)

    manifest = dict(
        built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_head=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
        python=platform.python_version(),
        lockfiles={p.name: sha256(p) for p in sorted((out / "lock").glob("*.txt"))},
        code=code, raw_data=data, splits=splits, subset_caches=caches,
        results_full=hash_tree(res, root, "*.csv"),
        results_synthetic=hash_tree(root / "results" / "synthetic", root, "*.csv"),
        analysis_outputs=hash_tree(root / "analysis_final_v2", root),
    )
    mpath = out / "audit_manifest.json"
    if args.verify:
        old = json.loads(mpath.read_text())
        changed = []
        for sect in ["code", "raw_data", "splits", "subset_caches", "results_full", "results_synthetic",
                     "analysis_outputs", "lockfiles"]:
            a, b = old.get(sect, {}), manifest[sect]
            for k in sorted(set(a) | set(b)):
                if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True):
                    changed.append(f"{sect}: {k}")
        print(f"{len(changed)} entries differ from {mpath.name} (built {old['built_utc']})")
        for c in changed[:200]:
            print("  ", c)
        return 1 if changed else 0

    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    V.to_csv(out / "cache_validation.csv", index=False)
    real = V[V.cache != "(none)"]
    lines = [
        "# Subset-cache validation (audit items 7 and 11)", "",
        f"Built {manifest['built_utc']} at git {manifest['git_head'][:7]} (dirty: {manifest['git_dirty']}).", "",
        f"- Cache files: {len(real)} across {real.dataset_id.nunique()} datasets and {real.label.nunique()} labels.",
        f"- Cache files whose subset differs from at least one ok result row: {int((real.rows_mismatching_subset > 0).sum())}.",
        f"- Cache files with a stored seed: {int(real.seed_stored.sum())}; seed differs from the split seed: {int((~real.seed_ok).sum())}.",
        f"- Cache files with no result rows: {int((real.result_rows == 0).sum())}.",
        f"- (label, fold) groups with ok rows but no cache file: {int((V.cache == '(none)').sum())}"
        " (selectors written by scripts that do not cache, e.g. `all`).",
        "", "Hashes of data, splits, code, caches, result CSVs and analysis outputs are in `audit_manifest.json`;",
        "`build_manifest.py --verify` recomputes them and lists any change.",
    ]
    (out / "cache_validation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
