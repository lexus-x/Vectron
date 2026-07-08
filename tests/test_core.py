"""Core tests for Vectron components."""

import numpy as np
import pytest

from vectron.distance import cosine_similarity_batch, l2_distance_batch, dot_product_batch
from vectron.bruteforce import BruteForceIndex
from vectron.hnsw import HNSWIndex, HNSWConfig
from vectron.quantizer import ProductQuantizer


# --- Distance Tests ---

class TestDistance:
    def test_cosine_identical(self):
        v = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        sim = cosine_similarity_batch(q, v)
        assert abs(sim[0] - 1.0) < 1e-5

    def test_cosine_orthogonal(self):
        v = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        q = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sim = cosine_similarity_batch(q, v)
        assert abs(sim[0]) < 1e-5

    def test_cosine_batch(self):
        v = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32) / np.sqrt([1, 1, 2])
        q = np.array([1, 0, 0], dtype=np.float32)
        sim = cosine_similarity_batch(q, v)
        assert sim.shape == (3,)
        assert sim[0] > sim[2] > sim[1]

    def test_l2_identical(self):
        v = np.array([[1, 2, 3]], dtype=np.float32)
        q = np.array([1, 2, 3], dtype=np.float32)
        dist = l2_distance_batch(q, v)
        assert abs(dist[0]) < 1e-5

    def test_l2_known_distance(self):
        v = np.array([[0, 0, 0]], dtype=np.float32)
        q = np.array([3, 4, 0], dtype=np.float32)
        dist = l2_distance_batch(q, v)
        assert abs(dist[0] - 25) < 1e-5  # 3^2 + 4^2 = 25

    def test_dot_product(self):
        v = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        q = np.array([1, 1, 1], dtype=np.float32)
        dots = dot_product_batch(q, v)
        assert abs(dots[0] - 6) < 1e-5
        assert abs(dots[1] - 15) < 1e-5


# --- Brute Force Tests ---

class TestBruteForce:
    def test_basic_search(self):
        bf = BruteForceIndex(3, "cosine")
        bf.add(np.array([1, 0, 0], dtype=np.float32))
        bf.add(np.array([0, 1, 0], dtype=np.float32))
        bf.add(np.array([0, 0, 1], dtype=np.float32))

        results = bf.search(np.array([1, 0, 0], dtype=np.float32), k=2)
        assert len(results) == 2
        assert results[0][0] == 0  # closest to [1,0,0]

    def test_l2_search(self):
        bf = BruteForceIndex(3, "l2")
        bf.add(np.array([0, 0, 0], dtype=np.float32))
        bf.add(np.array([1, 0, 0], dtype=np.float32))
        bf.add(np.array([10, 0, 0], dtype=np.float32))

        results = bf.search(np.array([1, 0, 0], dtype=np.float32), k=2)
        assert results[0][0] == 1  # closest to [1,0,0]

    def test_batch_search(self):
        bf = BruteForceIndex(3, "cosine")
        for i in range(10):
            v = np.random.randn(3).astype(np.float32)
            v /= np.linalg.norm(v)
            bf.add(v)

        queries = np.random.randn(5, 3).astype(np.float32)
        results = bf.batch_search(queries, k=3)
        assert len(results) == 5
        assert all(len(r) == 3 for r in results)


# --- HNSW Tests ---

class TestHNSW:
    def test_basic_add_search(self):
        dim = 16
        index = HNSWIndex(dim, HNSWConfig(M=8, ef_construction=50, ef_search=50, metric="cosine"))

        vectors = np.random.randn(100, dim).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

        for v in vectors:
            index.add(v)

        assert index.size == 100

        results = index.search(vectors[0], k=5)
        assert len(results) == 5
        assert results[0][0] == 0  # closest to itself

    def test_recall_on_easy_data(self):
        """HNSW should achieve >50% recall on well-separated clusters."""
        dim = 16
        rng = np.random.RandomState(42)

        # Create 5 well-separated clusters
        centers = rng.randn(5, dim).astype(np.float32)
        vectors = []
        for i in range(5):
            for _ in range(20):
                v = centers[i] + rng.randn(dim).astype(np.float32) * 0.1
                v /= np.linalg.norm(v)
                vectors.append(v)
        vectors = np.array(vectors, dtype=np.float32)

        # Build index
        index = HNSWIndex(dim, HNSWConfig(M=8, ef_construction=50, ef_search=50, metric="cosine"))
        for v in vectors:
            index.add(v)

        # Build ground truth
        bf = BruteForceIndex(dim, "cosine")
        for v in vectors:
            bf.add(v)

        # Test recall
        queries = vectors[:5]
        bf_results = bf.batch_search(queries, k=5)
        hnsw_results = index.batch_search(queries, k=5)

        total = 0
        found = 0
        for gt, pred in zip(bf_results, hnsw_results):
            gt_set = set(idx for idx, _ in gt)
            pred_set = set(idx for idx, _ in pred)
            found += len(gt_set & pred_set)
            total += len(gt_set)

        recall = found / max(total, 1)
        assert recall > 0.5, f"Recall too low: {recall:.1%}"


# --- Product Quantizer Tests ---

class TestProductQuantizer:
    def test_encode_decode(self):
        dim = 64
        M = 8
        pq = ProductQuantizer(dim, M=M)

        vectors = np.random.randn(1000, dim).astype(np.float32)
        pq.train(vectors, n_iter=5)

        codes = pq.encode(vectors)
        assert codes.shape == (1000, M)
        assert codes.dtype == np.uint8

        decoded = pq.decode(codes)
        assert decoded.shape == (1000, dim)

    def test_compression_ratio(self):
        dim = 128
        M = 16
        pq = ProductQuantizer(dim, M=M)
        assert pq.compression_ratio == 4 * dim / M  # 32×

    def test_adc_search(self):
        dim = 32
        M = 4
        pq = ProductQuantizer(dim, M=M)

        vectors = np.random.randn(500, dim).astype(np.float32)
        pq.train(vectors, n_iter=10)
        codes = pq.encode(vectors)

        query = vectors[0]
        results = pq.adc_scan(query, codes, k=5)
        assert len(results) == 5
        assert results[0][0] == 0  # closest to itself


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
