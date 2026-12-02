"""Results backup after E17-E19 and the D-046 regeneration (Nov 17, 2026)."""
import zipfile, sys
from pathlib import Path
root = Path(".").resolve(); bk = root.parents[1] / "backups"
SKIP_NAMES = {"synthetic_baselines.log", "nonlinear_run.log.err"}
def add(z, top, skip_dirs=()):
    n = 0
    for f in sorted((root / top).rglob("*")):
        rel = f.relative_to(root).as_posix()
        if not f.is_file() or f.name in SKIP_NAMES or any(rel.startswith(s) for s in skip_dirs):
            continue
        z.write(f, rel); n += 1
    return n
a = bk / "results_2026-11-17.zip"
with zipfile.ZipFile(a, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    n = sum(add(z, t, ("results_powershap_shap045/_openml_cache",)) for t in
            ["results", "results_full", "results_retiming", "results_fixedk", "results_powershap_shap045",
             "openml_cache", "analysis", "analysis_final_v2", "splits", "data_meta"])
    n += sum(add(z, f"results_audit/{x}") for x in [] ) 
    for f in sorted((root / "results_audit").glob("*")):
        if f.is_file(): z.write(f, f.relative_to(root).as_posix()); n += 1
print(a, n, "files", round(a.stat().st_size / 2**20, 1), "MB", flush=True)
b = bk / "predictions_2026-11-17.zip"
with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
    m = add(z, "results_audit/predictions")
print(b, m, "files", round(b.stat().st_size / 2**20, 1), "MB", flush=True)
for p in (a, b):
    with zipfile.ZipFile(p) as z:
        bad = z.testzip(); print(p.name, "CRC ok" if bad is None else f"BAD {bad}", flush=True)
