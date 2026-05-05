from __future__ import annotations

import warnings

import numpy as np
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans


def run_hdbscan(embedding_50d: np.ndarray, valid_count: int, random_state: int) -> tuple[np.ndarray, HDBSCAN | None]:
    if valid_count < 5:
        warnings.warn(
            f"Skipping HDBSCAN because only {valid_count} valid rows are available; assigning all points to noise.",
            UserWarning,
        )
        return np.full(valid_count, -1, dtype=int), None

    min_cluster_size = max(5, int(np.sqrt(valid_count)))
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=None,
        metric="euclidean",
        prediction_data=True,
    )
    labels = clusterer.fit_predict(embedding_50d)
    return labels.astype(int), clusterer


def run_kmeans(embedding_50d: np.ndarray, k: int, random_state: int) -> tuple[np.ndarray, KMeans]:
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(embedding_50d)
    return labels.astype(int), model
