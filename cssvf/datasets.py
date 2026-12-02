"""Benchmark datasets (paper Section 5.1).

All cleaning lives here. Rules, fixed in advance:
  1. classes with fewer than 10 instances are removed;
  2. exact duplicate rows are removed from KDDCup99;
  3. covertype, fars and KDDCup99 training folds are capped at 50,000 rows
     (applied in the runner, inside each training fold, never to test folds);
  4. imputation and one-hot encoding are fitted inside each training fold
     (see ``make_preprocessor``);
  5. target leakage (D-014): a feature column that is a deterministic function of
     the target -- constant within every class but not constant overall -- is
     dropped and listed as ``leakage_dropped``. Columns where one value with
     support >= 10 has class purity >= 0.99 are only flagged (``purity_flags``)
     for manual review, never dropped automatically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

MIN_CLASS_SIZE = 10
TRAIN_CAP = 50_000
PURITY_FLAG = 0.99       # rule 5: flag a column value this pure for one class ...
PURITY_SUPPORT = 10      # ... if it occurs at least this often


@dataclass(frozen=True)
class DatasetSpec:
    openml_id: int
    name: str
    domain: str
    capped: bool = False
    dedupe: bool = False
    pilot: bool = False


# Concept log K16 / C-006: lymph replaced by letter.
BENCHMARK: list[DatasetSpec] = [
    DatasetSpec(40707, "allbp", "medicine", pilot=True),
    DatasetSpec(40682, "thyroid-new", "medicine"),
    DatasetSpec(35, "dermatology", "medicine", pilot=True),
    DatasetSpec(6, "letter", "handwriting"),
    DatasetSpec(5, "arrhythmia", "medicine"),
    DatasetSpec(1466, "cardiotocography", "medicine"),
    DatasetSpec(1106, "GCM", "gene expression", pilot=True),
    DatasetSpec(1515, "micro-mass", "microbiology"),
    DatasetSpec(181, "yeast", "biology", pilot=True),
    DatasetSpec(39, "ecoli", "biology"),
    DatasetSpec(30, "page-blocks", "document analysis", pilot=True),
    DatasetSpec(40685, "shuttle", "aerospace"),
    DatasetSpec(182, "satimage", "remote sensing"),
    DatasetSpec(40691, "wine-quality-red", "food science"),
    DatasetSpec(40498, "wine-quality-white", "food science"),
    DatasetSpec(2, "anneal", "manufacturing"),
    DatasetSpec(40670, "dna", "genomics"),
    DatasetSpec(1476, "gas-drift", "chemical sensing"),
    DatasetSpec(1475, "first-order-theorem-proving", "automated reasoning"),
    DatasetSpec(40672, "fars", "traffic safety", capped=True),
    DatasetSpec(1596, "covertype", "ecology", capped=True),
    DatasetSpec(1113, "KDDCup99", "network security", capped=True, dedupe=True),
]
BY_ID = {d.openml_id: d for d in BENCHMARK}


def load_raw(openml_id: int, cache_dir: str | Path | None = None):
    """Download (or read from cache) an OpenML dataset. Returns X (DataFrame), y (Series), info."""
    import openml

    if cache_dir is not None:
        openml.config.set_root_cache_directory(str(cache_dir))
    ds = openml.datasets.get_dataset(
        openml_id, download_data=True, download_qualities=True, download_features_meta_data=True
    )
    X, y, categorical, names = ds.get_data(target=ds.default_target_attribute)
    info = {
        "openml_id": openml_id,
        "name": ds.name,
        "version": int(ds.version),
        "target": ds.default_target_attribute,
        "licence": getattr(ds, "licence", None),
        "n_raw": int(len(X)),
        "p_raw": int(X.shape[1]),
        "class_counts_raw": {str(k): int(v) for k, v in y.value_counts().items()},
        "categorical_columns": [n for n, c in zip(names, categorical) if c],
    }
    return X, y, info


def leakage_columns(X: pd.DataFrame, y) -> list[str]:
    """Rule 5: columns constant within every class (NaN counts as a value) but not constant overall."""
    y = pd.Series(np.asarray(y), index=X.index)
    out = []
    for c in X.columns:
        col = X[c]
        if col.nunique(dropna=False) > 1 and (col.groupby(y).nunique(dropna=False) <= 1).all():
            out.append(str(c))
    return out


def purity_flags(X: pd.DataFrame, y, threshold: float = PURITY_FLAG, support: int = PURITY_SUPPORT) -> dict:
    """Rule 5 flag: {column: [(value, support, purity, class)]} for values whose class purity >= threshold."""
    y = pd.Series(np.asarray(y), index=X.index)
    flags = {}
    for c in X.columns:
        col = X[c]
        vc = col.value_counts()
        vc = vc[vc >= support]
        hits = []
        for v, n in vc.items():
            share = y[col == v].value_counts(normalize=True)
            if share.iloc[0] >= threshold:
                hits.append((str(v), int(n), round(float(share.iloc[0]), 4), str(share.index[0])))
        if hits:
            flags[str(c)] = hits
    return flags


def clean(X: pd.DataFrame, y: pd.Series, spec: DatasetSpec):
    """Apply the fixed cleaning rules 1, 2 and 5. Returns X, y (labels encoded 0..K-1), report."""
    report: dict = {}
    if spec.dedupe:
        before = len(X)
        both = pd.concat([X, y.rename("__target__")], axis=1).drop_duplicates()
        X, y = both.drop(columns="__target__"), both["__target__"]
        report["duplicates_removed"] = int(before - len(X))
    counts = y.value_counts()
    keep = counts[counts >= MIN_CLASS_SIZE].index
    dropped = {str(k): int(v) for k, v in counts.items() if k not in keep}
    mask = y.isin(keep).to_numpy()
    X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)
    report["classes_dropped"] = dropped
    labels = sorted(y.astype(str).unique())
    y_enc = y.astype(str).map({c: i for i, c in enumerate(labels)}).to_numpy()
    report["labels"] = labels
    leak = leakage_columns(X, y_enc)
    if leak:
        X = X.drop(columns=leak)
    report["leakage_dropped"] = leak
    report["purity_flags"] = purity_flags(X, y_enc)
    counts_after = np.bincount(y_enc)
    report.update(
        n=int(len(y_enc)),
        p=int(X.shape[1]),
        K=int(len(labels)),
        class_counts={labels[i]: int(c) for i, c in enumerate(counts_after)},
        imbalance_ratio=float(counts_after.max() / counts_after.min()),
        missing_values=int(X.isna().sum().sum()),
    )
    return X, y_enc, report


def make_preprocessor(X: pd.DataFrame):
    """Median/mode imputation and one-hot encoding, to be fitted on a training fold only."""
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cat,
            ),
        ],
        verbose_feature_names_out=False,
    )


def cap_training_rows(train_idx: np.ndarray, y: np.ndarray, seed: int, cap: int = TRAIN_CAP) -> np.ndarray:
    """Stratified cap on a training fold (rule 3).

    Classes smaller than their proportional share of the cap are kept whole;
    the remaining budget is shared proportionally among the larger classes.
    """
    if len(train_idx) <= cap:
        return train_idx
    rng = np.random.default_rng(seed)
    yt = y[train_idx]
    classes, counts = np.unique(yt, return_counts=True)
    quota = dict(zip(classes, counts.astype(float)))
    budget, large = float(cap), list(classes)
    while True:  # water-filling: keep small classes whole
        share = {k: budget * quota[k] / sum(quota[c] for c in large) for k in large}
        small = [k for k in large if quota[k] <= share[k]]
        if not small:
            break
        for k in small:
            budget -= quota[k]
            large.remove(k)
    keep = []
    for k in classes:
        members = train_idx[yt == k]
        n_k = len(members) if k not in large else int(round(share[k]))
        keep.append(members if n_k >= len(members) else rng.choice(members, n_k, replace=False))
    return np.sort(np.concatenate(keep))


def dataset_card(spec: DatasetSpec, info: dict, report: dict) -> str:
    lines = [
        f"OpenML {spec.openml_id} {info['name']} v{info['version']} ({spec.domain})",
        f"  raw:   n={info['n_raw']} p={info['p_raw']} classes={info['class_counts_raw']}",
        f"  clean: n={report['n']} p={report['p']} K={report['K']} IR={report['imbalance_ratio']:.1f}",
        f"         classes={report['class_counts']}",
        f"  dropped classes: {report['classes_dropped'] or 'none'}"
        + (f"; duplicates removed: {report['duplicates_removed']}" if "duplicates_removed" in report else ""),
        f"  missing values: {report['missing_values']}",
        f"  leakage dropped (rule 5): {report.get('leakage_dropped') or 'none'}",
        f"  purity flags for manual review (rule 5): {report.get('purity_flags') or 'none'}",
    ]
    return "\n".join(lines)


def write_metadata(records: list[dict], folder: str | Path = "data_meta") -> None:
    """Write raw+clean metadata as JSON and the paper table as CSV."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "datasets.json").write_text(json.dumps(records, indent=2))
    rows = [
        {
            "openml_id": r["info"]["openml_id"],
            "name": r["info"]["name"],
            "version": r["info"]["version"],
            "domain": r["domain"],
            "n": r["report"]["n"],
            "p_raw": r["report"]["p"],
            "p_encoded": r.get("p_encoded"),
            "K": r["report"]["K"],
            "majority": max(r["report"]["class_counts"].values()),
            "minority": min(r["report"]["class_counts"].values()),
            "imbalance_ratio": round(r["report"]["imbalance_ratio"], 2),
            "classes_dropped": len(r["report"]["classes_dropped"]),
        }
        for r in records
    ]
    pd.DataFrame(rows).to_csv(folder / "dataset_table.csv", index=False)
