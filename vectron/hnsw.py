"""
HNSW (Hierarchical Navigable Small World) graph index.

A from-scratch implementation of the HNSW algorithm for approximate
nearest neighbor search. This is the algorithm behind Milvus, Qdrant,
and Weaviate.

Key design decisions:
- SoA (Structure of Arrays) layout for SIMD-friendly memory access
- NumPy arrays for all hot-path operations (SIMD via BLAS)
- Lock-free graph construction (single-threaded but designed for extension)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .distance import METRICS, METRIC_KIND


@dataclass
class HNSWConfig:
    """HNSW hyperparameters."""
    M: int = 16              # Max connections per node (higher = better recall, more memory)
    ef_construction: int = 200  # Beam width during construction (higher = better graph quality)
    ef_search: int = 50        # Beam width during search (higher = better recall, slower)
    max_level: int = 16        # Max number of layers
    metric: str = "cosine"     # Distance metric

    @property
    def ml(self) -> float:
        """Level generation factor: 1/ln(M)."""
        return 1.0 / math.log(self.M)


class HNSWIndex:
    """
    HNSW index for approximate nearest neighbor search.

    Architecture:
    - Layer 0: Full graph (all vectors connected)
    - Layer 1..L: Sparse graphs (random subset, exponentially fewer nodes)
    - Search: Greedy descent from top layer, then beam search on layer 0

    Storage:
    - Vectors stored in contiguous float32 array (SoA layout, SIMD-friendly)
    - Graph stored as adjacency lists (list of int arrays per layer)
    - Entry point tracked per layer
    """

    def __init__(self, dim: int, config: HNSWConfig | None = None):
        self.dim = dim
        self.config = config or HNSWConfig()

        # Distance function (SIMD-accelerated)
        self._dist_fn = METRICS[self.config.metric]
        self._is_similarity = METRIC_KIND[self.config.metric] == "similarity"

        # Vector storage (SoA layout — contiguous float32 for SIMD)
        self._vectors: NDArray[np.float32] = np.empty((0, dim), dtype=np.float32)
        self._n_vectors = 0

        # Graph structure: layer -> node -> [neighbors]
        self._graph: list[dict[int, list[int]]] = [{}]

        # Entry point (highest layer's starting node)
        self._entry_point: int | None = None
        self._max_layer = 0

        # Node metadata
        self._node_levels: dict[int, int] = {}  # node_id -> max level

    @property
    def size(self) -> int:
        return self._n_vectors

    def _allocate_vector_slot(self) -> int:
        """Allocate a new slot in the vector array."""
        idx = self._n_vectors
        self._n_vectors += 1
        if self._n_vectors > self._vectors.shape[0]:
            # Grow by 2x to amortize allocation
            new_size = max(64, self._vectors.shape[0] * 2)
            new_vectors = np.empty((new_size, self.dim), dtype=np.float32)
            new_vectors[:self._vectors.shape[0]] = self._vectors
            self._vectors = new_vectors
        return idx

    def _get_vector(self, idx: int) -> NDArray[np.float32]:
        return self._vectors[idx]

    def _distance(self, idx_a: int, idx_b: int) -> float:
        """Compute cosine distance between two stored vectors (inline, no function call overhead)."""
        vec_a = self._vectors[idx_a]
        vec_b = self._vectors[idx_b]
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def _distance_to_query(self, query: NDArray[np.float32], idx: int) -> float:
        """Compute distance from query to a stored vector."""
        return float(self._dist_fn(query, self._vectors[idx:idx+1])[0])

    def _distance_batch(self, query: NDArray[np.float32], indices: list[int]) -> NDArray[np.float32]:
        """Compute cosine distances from query to multiple vectors (SIMD batch)."""
        if not indices:
            return np.array([], dtype=np.float32)
        batch = self._vectors[indices]
        # Inline cosine similarity for speed
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return np.zeros(len(indices), dtype=np.float32)
        q = query / query_norm
        dots = batch @ q
        norms = np.linalg.norm(batch, axis=1)
        mask = norms > 0
        dots[mask] /= norms[mask]
        dots[~mask] = 0
        return dots.astype(np.float32)

    def _select_neighbors_heuristic(
        self,
        candidates: list[tuple[float, int]],
        M: int,
    ) -> list[int]:
        """Select best M neighbors (simple top-M by distance for speed)."""
        if len(candidates) <= M:
            return [c[1] for c in candidates]

        # Sort by similarity (descending) or distance (ascending)
        if self._is_similarity:
            candidates.sort(key=lambda x: -x[0])
        else:
            candidates.sort(key=lambda x: x[0])

        return [c[1] for c in candidates[:M]]

    def _search_layer(
        self,
        query: NDArray[np.float32],
        entry_points: list[int],
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """
        Beam search on a single layer.

        Returns top-ef candidates sorted by distance.
        """
        visited = set(entry_points)
        candidates = []  # min-heap (by distance)
        results = []     # max-heap (by distance, keeps top-ef)

        # Initialize with entry points
        for ep in entry_points:
            dist = self._distance_to_query(query, ep)
            candidates.append((dist, ep))
            results.append((dist, ep))

        if self._is_similarity:
            results.sort(key=lambda x: -x[0])  # worst similarity first
        else:
            results.sort(key=lambda x: x[0])   # worst distance first (max heap)

        while candidates:
            # Get closest candidate
            if self._is_similarity:
                candidates.sort(key=lambda x: -x[0])
            else:
                candidates.sort(key=lambda x: x[0])
            curr_dist, curr = candidates.pop(0)

            # Check if we should stop
            if self._is_similarity:
                if results and curr_dist < results[-1][0] and len(results) >= ef:
                    break
            else:
                if results and curr_dist > results[-1][0] and len(results) >= ef:
                    break

            # Explore neighbors
            neighbors = self._graph[layer].get(curr, [])
            if not neighbors:
                continue

            # Batch distance computation (SIMD)
            neighbor_dists = self._distance_batch(query, neighbors)

            for neighbor, dist in zip(neighbors, neighbor_dists):
                if neighbor in visited:
                    continue
                visited.add(neighbor)

                dist = float(dist)

                # Check if this is better than worst in results
                if self._is_similarity:
                    if len(results) < ef or dist > results[-1][0]:
                        candidates.append((dist, neighbor))
                        results.append((dist, neighbor))
                        results.sort(key=lambda x: -x[0])
                        if len(results) > ef:
                            results.pop()
                else:
                    if len(results) < ef or dist < results[-1][0]:
                        candidates.append((dist, neighbor))
                        results.append((dist, neighbor))
                        results.sort(key=lambda x: x[0])
                        if len(results) > ef:
                            results.pop()

        return results

    def add(self, vector: NDArray[np.float32]) -> int:
        """Add a vector to the index. Returns the assigned ID."""
        idx = self._allocate_vector_slot()
        self._vectors[idx] = vector.astype(np.float32)

        # Determine level for this node (exponential distribution)
        level = int(-math.log(random.random()) * self.config.ml)
        level = min(level, self.config.max_level)
        self._node_levels[idx] = level

        # Ensure graph layers exist
        while len(self._graph) <= level:
            self._graph.append({})

        if self._entry_point is None:
            # First node
            self._entry_point = idx
            self._max_layer = level
            for l in range(level + 1):
                self._graph[l][idx] = []
            return idx

        # Search from top layer down to level+1
        curr = self._entry_point
        for l in range(self._max_layer, level, -1):
            result = self._search_layer(vector, [curr], 1, l)
            if result:
                curr = result[0][1]

        # Insert on layers 0..level
        for l in range(min(level, self._max_layer), -1, -1):
            # Find neighbors
            candidates = self._search_layer(
                vector, [curr], self.config.ef_construction, l
            )
            M = self.config.M if l > 0 else self.config.M * 2

            # Select neighbors
            neighbors = self._select_neighbors_heuristic(candidates, M)
            self._graph[l][idx] = neighbors

            # Add reverse connections
            for neighbor in neighbors:
                if neighbor not in self._graph[l]:
                    self._graph[l][neighbor] = []
                self._graph[l][neighbor].append(idx)

                # Prune if too many connections
                if len(self._graph[l][neighbor]) > M:
                    # Re-select using heuristic
                    nn_dists = [(self._distance(neighbor, n), n) for n in self._graph[l][neighbor]]
                    self._graph[l][neighbor] = self._select_neighbors_heuristic(nn_dists, M)

            curr = candidates[0][1] if candidates else curr

        # Update entry point
        if level > self._max_layer:
            self._max_layer = level
            self._entry_point = idx

        return idx

    def search(
        self,
        query: NDArray[np.float32],
        k: int = 10,
        ef: int | None = None,
    ) -> list[tuple[int, float]]:
        """
        Search for k nearest neighbors.

        Returns list of (vector_id, distance) tuples, sorted by distance.
        """
        if self._entry_point is None:
            return []

        ef = ef or max(self.config.ef_search, k)

        # Greedy descent from top layer
        curr = self._entry_point
        for l in range(self._max_layer, 0, -1):
            result = self._search_layer(query, [curr], 1, l)
            if result:
                curr = result[0][1]

        # Beam search on layer 0
        candidates = self._search_layer(query, [curr], ef, 0)

        # Sort and return top-k
        if self._is_similarity:
            candidates.sort(key=lambda x: -x[0])
        else:
            candidates.sort(key=lambda x: x[0])

        return [(idx, dist) for dist, idx in candidates[:k]]

    def batch_search(
        self,
        queries: NDArray[np.float32],
        k: int = 10,
        ef: int | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Search for multiple queries."""
        return [self.search(q, k, ef) for q in queries]
