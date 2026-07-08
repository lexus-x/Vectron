"""
Product Quantization (PQ) for vector compression.

Compresses a dim-dimensional float32 vector into M bytes by:
1. Splitting the vector into M sub-vectors
2. Clustering each sub-space into 256 centroids (1 byte per sub-vector)
3. Storing only the centroid indices (M bytes per vector instead of 4*dim bytes)

This is the compression technique used by Faiss, ScaNN, and Milvus.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class ProductQuantizer:
    """
    Product Quantizer for vector compression.

    Parameters:
        dim: Vector dimensionality
        M: Number of sub-quantizers (compression factor)
        n_clusters: Number of clusters per sub-quantizer (default 256 = 1 byte)

    Compression ratio: 4*dim / M bytes per vector
    For dim=768, M=96: 3072 bytes → 96 bytes (32× compression)
    """

    def __init__(self, dim: int, M: int = 96, n_clusters: int = 256):
        self.dim = dim
        self.M = M
        self.n_clusters = n_clusters
        self.sub_dim = dim // M

        # Codebooks: (M, n_clusters, sub_dim)
        self.codebooks: NDArray[np.float32] | None = None
        self.trained = False

    def train(self, vectors: NDArray[np.float32], n_iter: int = 20) -> None:
        """
        Train the product quantizer using k-means on each sub-space.

        Args:
            vectors: (n, dim) training vectors
            n_iter: Number of k-means iterations
        """
        n = vectors.shape[0]
        self.codebooks = np.zeros((self.M, self.n_clusters, self.sub_dim), dtype=np.float32)

        for m in range(self.M):
            # Extract sub-vectors
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub_vectors = vectors[:, start:end].copy()

            # Initialize centroids using k-means++
            centroids = self._kmeans_plus_plus(sub_vectors, self.n_clusters)

            # Run k-means
            for _ in range(n_iter):
                # Assign to nearest centroid
                dists = self._pairwise_l2(sub_vectors, centroids)
                assignments = np.argmin(dists, axis=1)

                # Update centroids
                new_centroids = np.zeros_like(centroids)
                counts = np.zeros(self.n_clusters, dtype=np.int32)
                for i in range(n):
                    c = assignments[i]
                    new_centroids[c] += sub_vectors[i]
                    counts[c] += 1

                mask = counts > 0
                new_centroids[mask] /= counts[mask, None]
                # Keep old centroids for empty clusters
                new_centroids[~mask] = centroids[~mask]
                centroids = new_centroids

            self.codebooks[m] = centroids

        self.trained = True

    def _kmeans_plus_plus(
        self, vectors: NDArray[np.float32], k: int
    ) -> NDArray[np.float32]:
        """K-means++ initialization."""
        n = vectors.shape[0]
        centroids = np.empty((k, vectors.shape[1]), dtype=np.float32)

        # First centroid: random
        idx = np.random.randint(n)
        centroids[0] = vectors[idx]

        for i in range(1, k):
            # Distance to nearest existing centroid
            dists = self._pairwise_l2(vectors, centroids[:i])
            min_dists = np.min(dists, axis=1)
            min_dists = np.maximum(min_dists, 0)

            # Sample proportional to distance squared
            probs = min_dists / min_dists.sum()
            idx = np.random.choice(n, p=probs)
            centroids[i] = vectors[idx]

        return centroids

    def _pairwise_l2(
        self, a: NDArray[np.float32], b: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Compute pairwise L2 distances: (n, d) vs (k, d) → (n, k)."""
        a_sq = np.sum(a * a, axis=1, keepdims=True)  # (n, 1)
        b_sq = np.sum(b * b, axis=1, keepdims=True).T  # (1, k)
        ab = a @ b.T  # (n, k)
        dists = a_sq + b_sq - 2 * ab
        np.maximum(dists, 0, out=dists)
        return dists

    def encode(self, vectors: NDArray[np.float32]) -> NDArray[np.uint8]:
        """
        Encode vectors into PQ codes.

        Args:
            vectors: (n, dim) float32 vectors

        Returns:
            (n, M) uint8 codes (one byte per sub-quantizer)
        """
        if not self.trained:
            raise RuntimeError("Quantizer not trained. Call train() first.")

        n = vectors.shape[0]
        codes = np.empty((n, self.M), dtype=np.uint8)

        for m in range(self.M):
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub_vectors = vectors[:, start:end]

            # Find nearest centroid for each sub-vector
            dists = self._pairwise_l2(sub_vectors, self.codebooks[m])
            codes[:, m] = np.argmin(dists, axis=1).astype(np.uint8)

        return codes

    def decode(self, codes: NDArray[np.uint8]) -> NDArray[np.float32]:
        """
        Decode PQ codes back to approximate vectors.

        Args:
            codes: (n, M) uint8 codes

        Returns:
            (n, dim) approximate float32 vectors
        """
        if not self.trained:
            raise RuntimeError("Quantizer not trained.")

        n = codes.shape[0]
        vectors = np.empty((n, self.dim), dtype=np.float32)

        for m in range(self.M):
            start = m * self.sub_dim
            end = start + self.sub_dim
            vectors[:, start:end] = self.codebooks[m][codes[:, m]]

        return vectors

    def compute_codebook_dists(self, query: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        """
        Precompute distances from query to all codebook centroids.

        For asymmetric distance computation (ADC): distance(query, code) =
        sum over m of distance(query_sub[m], codebook[m][code[m]])

        Returns:
            List of M arrays, each (n_clusters,) distances
        """
        dists = []
        for m in range(self.M):
            start = m * self.sub_dim
            end = start + self.sub_dim
            q_sub = query[start:end].reshape(1, -1)
            # L2 distance from query sub-vector to all centroids
            d = self._pairwise_l2(q_sub, self.codebooks[m])[0]
            dists.append(d)
        return dists

    def adc_scan(
        self,
        query: NDArray[np.float32],
        codes: NDArray[np.uint8],
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """
        Asymmetric Distance Computation (ADC) scan.

        Computes approximate distances from query to all encoded vectors
        using precomputed codebook distances. O(n * M) instead of O(n * dim).

        Args:
            query: (dim,) query vector
            codes: (n, M) encoded database vectors
            k: Number of results

        Returns:
            Top-k (index, distance) pairs
        """
        n = codes.shape[0]
        codebook_dists = self.compute_codebook_dists(query)

        # Sum distances across sub-quantizers
        total_dists = np.zeros(n, dtype=np.float32)
        for m in range(self.M):
            total_dists += codebook_dists[m][codes[:, m]]

        # Top-k
        top_k = np.argpartition(total_dists, k)[:k]
        top_k = top_k[np.argsort(total_dists[top_k])]

        return [(int(i), float(total_dists[i])) for i in top_k]

    @property
    def compression_ratio(self) -> float:
        """Compression ratio: original bytes / compressed bytes."""
        return (4 * self.dim) / self.M

    @property
    def memory_per_vector_bytes(self) -> int:
        return self.M
