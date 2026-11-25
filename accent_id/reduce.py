"""Nuisance reduction before cosine kNN. Every step is fit on training rows only."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


class Reducer:
    """Chain of reduction steps from config `reduce.steps`, followed by L2 normalisation.

    Implemented: zscore. Planned for Milestone 3: pca_whiten, lda.
    """

    KNOWN = {"zscore"}

    def __init__(self, steps: list[str]):
        unknown = [s for s in steps if s not in self.KNOWN]
        if unknown:
            raise NotImplementedError(f"Reduction steps {unknown} are not implemented yet (Milestone 3).")
        self.steps = list(steps)
        self.fitted: list = []
        self.n_fit_rows: int | None = None  # kept for the leakage test

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Reducer":
        self.fitted = []
        self.n_fit_rows = len(X)
        Z = X
        for step in self.steps:
            if step == "zscore":
                tr = StandardScaler().fit(Z)
            self.fitted.append(tr)
            Z = tr.transform(Z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=np.float64)
        for tr in self.fitted:
            Z = tr.transform(Z)
        return l2_normalize(Z).astype(np.float32)
