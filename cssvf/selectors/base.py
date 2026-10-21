"""Common interface for every feature selector in the benchmark.

Every selector, including CS-SVF and all baselines, implements this
interface so that the runner can treat them identically.
"""

from __future__ import annotations

import numpy as np


class Selector:
    """Base class. Subclasses set ``name`` and implement ``fit``."""

    name: str = "base"

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int) -> "Selector":
        raise NotImplementedError

    def global_subset(self) -> list[int]:
        """Column indices of the single selected subset (the union for class-based methods)."""
        raise NotImplementedError

    def class_subsets(self) -> dict[int, list[int]] | None:
        """Per-class subsets keyed by encoded class label, or None for global methods."""
        return None
