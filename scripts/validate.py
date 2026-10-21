"""Validate result files before they enter the analysis.

Usage:  python scripts/validate.py results/            (all files)
        python scripts/validate.py results/181/cs_svf__xgb.csv

Rejects a file with missing or extra columns, metric values out of range,
duplicate (repeat, fold, mode) rows, an unknown mode or status, or a git
commit different from the one given with --commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cssvf.schema import COLUMNS, MODES, STATUSES, UNIT_INTERVAL  # noqa: E402


def check_file(path: Path, commit: str | None, expected_folds: int | None) -> list[str]:
    errors = []
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in COLUMNS]
    if missing:
        errors.append(f"missing columns: {missing}")
    if extra:
        errors.append(f"unexpected columns: {extra}")
    if missing:
        return errors
    ok = df[df["status"] == "ok"]
    for c in UNIT_INTERVAL:
        v = ok[c].dropna()
        if ((v < 0) | (v > 1)).any():
            errors.append(f"{c} outside [0, 1]")
    if ((ok["mcc"].dropna() < -1) | (ok["mcc"].dropna() > 1)).any():
        errors.append("mcc outside [-1, 1]")
    if (ok["log_loss"].dropna() < 0).any():
        errors.append("negative log_loss")
    for c in ["macro_f1", "balanced_acc", "mcc"]:
        if ok[c].isna().any():
            errors.append(f"{c} has missing values in ok rows")
    if not set(df["mode"]).issubset(MODES):
        errors.append(f"unknown mode(s): {set(df['mode']) - MODES}")
    if not set(df["status"]).issubset(STATUSES):
        errors.append(f"unknown status(es): {set(df['status']) - STATUSES}")
    if df.duplicated(["dataset_id", "repeat", "fold", "selector", "classifier", "mode"]).any():
        errors.append("duplicate (repeat, fold, mode) rows")
    if commit is not None and (df["git_commit"] != commit).any():
        errors.append(f"git_commit differs from {commit}")
    if expected_folds is not None:
        for mode, g in df.groupby("mode"):
            if len(g) != expected_folds:
                errors.append(f"mode {mode}: {len(g)} rows, expected {expected_folds}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--commit", default=None)
    ap.add_argument("--expected-folds", type=int, default=10)
    args = ap.parse_args()
    files = []
    for p in map(Path, args.paths):
        files += sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    bad = 0
    for f in files:
        errs = check_file(f, args.commit, args.expected_folds)
        if errs:
            bad += 1
            print(f"FAIL {f}")
            for e in errs:
                print(f"     - {e}")
        else:
            print(f"ok   {f}")
    print(f"{len(files) - bad}/{len(files)} files valid")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
