"""Brute-force exact nearest neighbor search (baseline)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .distance import METRICS, METRIC_KIND


class BruteForceIndex:
    """
    Brute-force exact nearest neighbor search.

    Stores all vectors and scans every one for each query.
    O(n * dim) per query — no approximation, no index.

    Used as the ground truth baseline for recall measurement.
    """

    def __init__(self, dim: int, metric: str = "cosine"):
        self.dim = dim
        self.metric = metric
        self._dist_fn = METRICS[metric]
        self._is_similarity = METRIC_KIND[metric] == "similarity"
        self._vectors: NDArray[np.float32] = np.empty((0, dim), dtype=np.float32)
        self._n = 0

    @property
    def size(self) -> int:
        return self._n

    def add(self, vector: NDArray[np.float32]) -> int:
        idx = self._n
        self._n += 1
        if self._n > self._vectors.shape[0]:
            new_size = max(64, self._vectors.shape[0] * 2)
            new_vecs = np.empty((new_size, self.dim), dtype=np.float32)
            new_vecs[:self._vectors.shape[0]] = self._vectors
            self._vectors = new_vecs
        self._vectors[idx] = vector.astype(np.float32)
        return idx

    def search(self, query: NDArray[np.float32], k: int = 10) -> list[tuple[int, float]]:
        if self._n == 0:
            return []

        # Compute distances to all vectors (SIMD batch)
        dists = self._dist_fn(query, self._vectors[:self._n])

        # Get top-k
        if self._is_similarity:
            top_k = np.argpartition(dists, -k)[-k:]
            top_k = top_k[np.argsort(dists[top_k])[::-1]]
        else:
            top_k = np.argpartition(dists, k)[:k]
            top_k = top_k[np.argsort(dists[top_k])]

        return [(int(i), float(dists[i])) for i in top_k]

    def batch_search(
        self,
        queries: NDArray[np.float32],
        k: int = 10,
    ) -> list[list[tuple[int, float]]]:
        return [self.search(q, k) for q in queries]
