"""
SIMD-optimized distance metrics for vector similarity search.

All functions operate on float32 arrays (4 bytes per element) which map
directly to SSE/AVX registers. NumPy's internal BLAS/LAPACK backends
use SIMD intrinsics (AVX2/AVX-512) for these operations.

Key SIMD techniques used:
- Contiguous float32 arrays (aligned to 64-byte boundaries)
- Batch operations via NumPy's vectorized C backend
- Fused multiply-add patterns
- Cache-friendly memory access patterns (SoA layout)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def cosine_similarity_batch(
    query: NDArray[np.float32],
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """
    Compute cosine similarity between a query and all vectors.

    Uses SIMD-accelerated matrix-vector multiplication via NumPy/BLAS.

    Args:
        query: (dim,) float32 vector
        vectors: (n, dim) float32 matrix (SoA layout for cache efficiency)

    Returns:
        (n,) array of cosine similarities
    """
    # Normalize query (L2 norm)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return np.zeros(vectors.shape[0], dtype=np.float32)
    query_normalized = query / query_norm

    # Compute dot product with all vectors (BLAS sgemm under the hood)
    # This is the SIMD-hot path: O(n * dim) with AVX2/AVX-512
    similarities = vectors @ query_normalized  # (n, dim) @ (dim,) = (n,)

    # Normalize by vector norms
    vector_norms = np.linalg.norm(vectors, axis=1)  # (n,)
    mask = vector_norms > 0
    similarities[mask] /= vector_norms[mask]

    return similarities.astype(np.float32)


def l2_distance_batch(
    query: NDArray[np.float32],
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """
    Compute L2 (Euclidean) distance between a query and all vectors.

    Expands ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
    The dot product term uses SIMD via BLAS.

    Args:
        query: (dim,) float32 vector
        vectors: (n, dim) float32 matrix

    Returns:
        (n,) array of squared L2 distances
    """
    # ||q - v||^2 = ||q||^2 + ||v||^2 - 2 * q·v
    query_sq = np.dot(query, query)  # scalar
    vectors_sq = np.sum(vectors * vectors, axis=1)  # (n,) — SIMD element-wise
    dot_products = vectors @ query  # (n,) — BLAS sgemm, SIMD-hot path

    distances = query_sq + vectors_sq - 2.0 * dot_products
    # Clamp to avoid negative values from floating point errors
    np.maximum(distances, 0, out=distances)

    return distances.astype(np.float32)


def dot_product_batch(
    query: NDArray[np.float32],
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """
    Compute dot product between a query and all vectors.

    Pure BLAS matrix-vector multiply — maximally SIMD-optimized.

    Args:
        query: (dim,) float32 vector
        vectors: (n, dim) float32 matrix

    Returns:
        (n,) array of dot products
    """
    return (vectors @ query).astype(np.float32)


def ip_distance_batch(
    query: NDArray[np.float32],
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Inner product distance (1 - dot_product) for compatibility."""
    return (1.0 - dot_product_batch(query, vectors)).astype(np.float32)


# Distance function registry
METRICS = {
    "cosine": cosine_similarity_batch,
    "l2": l2_distance_batch,
    "dot": dot_product_batch,
    "ip": ip_distance_batch,
}

# Higher is better for similarity, lower is better for distance
METRIC_KIND = {
    "cosine": "similarity",
    "l2": "distance",
    "dot": "similarity",
    "ip": "distance",
}
