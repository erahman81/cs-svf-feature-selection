"""Fixed outer folds (paper Section 5.4): repeated stratified 5-fold, two repeats.

Splits are generated once per dataset, saved to splits/{dataset_id}.json and
shared by every method. Students never re-split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
N_REPEATS = 2
BASE_SEED = 20261019


def make_splits(y: np.ndarray, dataset_id: int) -> list[dict]:
    """Return a list of {repeat, fold, seed, train, test} with index lists."""
    out = []
    for rep in range(N_REPEATS):
        seed = BASE_SEED + 1000 * dataset_id + rep
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append(
                {
                    "repeat": rep,
                    "fold": fold,
                    "seed": seed * 10 + fold,
                    "train": tr.tolist(),
                    "test": te.tolist(),
                }
            )
    return out


def save_splits(splits: list[dict], dataset_id: int, folder: str | Path = "splits") -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset_id}.json"
    path.write_text(json.dumps({"dataset_id": dataset_id, "splits": splits}))
    return path


def load_split(dataset_id: int, repeat: int, fold: int, folder: str | Path = "splits") -> dict:
    data = json.loads((Path(folder) / f"{dataset_id}.json").read_text())
    for s in data["splits"]:
        if s["repeat"] == repeat and s["fold"] == fold:
            return s
    raise KeyError(f"no split repeat={repeat} fold={fold} for dataset {dataset_id}")
