from __future__ import annotations

import numpy as np
import umap
from sklearn.decomposition import PCA


def _pad_components(projection: np.ndarray, target_components: int) -> np.ndarray:
    if projection.shape[1] >= target_components:
        return projection[:, :target_components]
    padding = np.zeros((projection.shape[0], target_components - projection.shape[1]), dtype=projection.dtype)
    return np.hstack([projection, padding])


def reduce_umap_50d(embeddings: np.ndarray, random_state: int) -> np.ndarray:
    sample_count = embeddings.shape[0]
    if sample_count < 3:
        if sample_count == 0:
            return np.zeros((0, 50), dtype=np.float32)
        projection = PCA(n_components=min(sample_count, embeddings.shape[1])).fit_transform(embeddings)
        return _pad_components(projection, 50)

    reducer = umap.UMAP(
        n_components=50,
        n_neighbors=min(15, sample_count - 1),
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)


def reduce_pca_2d(embeddings: np.ndarray) -> np.ndarray:
    sample_count = embeddings.shape[0]
    if sample_count == 0:
        return np.zeros((0, 2), dtype=np.float32)
    reducer = PCA(n_components=min(2, sample_count, embeddings.shape[1]))
    projection = reducer.fit_transform(embeddings)
    return _pad_components(projection, 2)


def reduce_umap_2d(embeddings: np.ndarray, random_state: int) -> np.ndarray:
    sample_count = embeddings.shape[0]
    if sample_count < 3:
        if sample_count == 0:
            return np.zeros((0, 2), dtype=np.float32)
        projection = PCA(n_components=min(2, sample_count, embeddings.shape[1])).fit_transform(embeddings)
        return _pad_components(projection, 2)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, sample_count - 1),
        min_dist=0.1,
        metric="cosine",
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)
