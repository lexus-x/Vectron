"""Benchmark CLI — compare HNSW vs brute force, measure recall and throughput."""

from __future__ import annotations

import json
import os
import time

import click
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.panel import Panel

from vectron.distance import cosine_similarity_batch, l2_distance_batch
from vectron.bruteforce import BruteForceIndex
from vectron.hnsw import HNSWIndex, HNSWConfig
from vectron.quantizer import ProductQuantizer

console = Console()


def generate_vectors(n: int, dim: int, seed: int = 42) -> np.ndarray:
    """Generate random unit vectors for benchmarking."""
    rng = np.random.RandomState(seed)
    vectors = rng.randn(n, dim).astype(np.float32)
    # Normalize to unit vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-8)
    return vectors


def compute_recall(
    ground_truth: list[list[tuple[int, float]]],
    predictions: list[list[tuple[int, float]]],
    k: int,
) -> float:
    """Compute recall@k: fraction of ground truth items found in predictions."""
    total = 0
    found = 0
    for gt, pred in zip(ground_truth, predictions):
        gt_set = set(idx for idx, _ in gt[:k])
        pred_set = set(idx for idx, _ in pred[:k])
        found += len(gt_set & pred_set)
        total += len(gt_set)
    return found / max(total, 1)


@click.group()
def main():
    """Vectron — SIMD vector search benchmarks."""
    pass


@main.command()
@click.option("-n", "--num-vectors", default=50000, help="Number of database vectors")
@click.option("-d", "--dim", default=128, help="Vector dimensionality")
@click.option("-k", default=10, help="Number of nearest neighbors")
@click.option("-q", "--num-queries", default=100, help="Number of query vectors")
@click.option("--metric", default="cosine", help="Distance metric: cosine, l2")
@click.option("-o", "--output", default="benchmarks/results/results.json")
def benchmark(num_vectors: int, dim: int, k: int, num_queries: int, metric: str, output: str):
    """Run full benchmark: HNSW recall, throughput, and PQ compression."""
    console.print(Panel.fit(
        "[bold cyan]Vectron Benchmark Suite[/bold cyan]\n"
        f"Vectors: {num_vectors:,} | Dim: {dim} | k: {k} | Metric: {metric}",
        title="🏃 Starting Benchmarks",
    ))

    # Generate data
    console.print("\n[bold]Phase 1:[/bold] Generating vectors...")
    vectors = generate_vectors(num_vectors, dim, seed=42)
    queries = generate_vectors(num_queries, dim, seed=99)
    console.print(f"  ✓ {num_vectors:,} vectors + {num_queries:,} queries (dim={dim})")

    results = {
        "config": {
            "num_vectors": num_vectors,
            "dim": dim,
            "k": k,
            "num_queries": num_queries,
            "metric": metric,
        }
    }

    # Phase 2: Brute force baseline
    console.print("\n[bold]Phase 2:[/bold] Brute force baseline...")
    bf = BruteForceIndex(dim, metric=metric)

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
                  console=console) as progress:
        task = progress.add_task("Indexing...", total=num_vectors)
        for i in range(num_vectors):
            bf.add(vectors[i])
            progress.advance(task)

    start = time.perf_counter()
    bf_results = bf.batch_search(queries, k=k)
    bf_time = time.perf_counter() - start

    results["brute_force"] = {
        "query_time_sec": bf_time,
        "queries_per_sec": num_queries / bf_time,
        "ms_per_query": bf_time / num_queries * 1000,
    }
    console.print(f"  ✓ {num_queries / bf_time:.0f} queries/sec ({bf_time / num_queries * 1000:.1f} ms/query)")

    # Phase 3: HNSW index
    console.print("\n[bold]Phase 3:[/bold] HNSW index...")
    hnsw_configs = {
        "HNSW (M=8, ef=100)": HNSWConfig(M=8, ef_construction=100, ef_search=100, metric=metric),
        "HNSW (M=8, ef=20)": HNSWConfig(M=8, ef_construction=100, ef_search=20, metric=metric),
        "HNSW (M=16, ef=100)": HNSWConfig(M=16, ef_construction=100, ef_search=100, metric=metric),
    }

    hnsw_results = {}

    for name, config in hnsw_configs.items():
        console.print(f"\n  [cyan]{name}[/cyan]")
        index = HNSWIndex(dim, config)

        # Build
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
                      console=console) as progress:
            task = progress.add_task("Building graph...", total=num_vectors)
            build_start = time.perf_counter()
            for i in range(num_vectors):
                index.add(vectors[i])
                progress.advance(task)
            build_time = time.perf_counter() - build_start

        # Search
        start = time.perf_counter()
        hnsw_search_results = index.batch_search(queries, k=k)
        search_time = time.perf_counter() - start

        # Recall
        recall = compute_recall(bf_results, hnsw_search_results, k)

        hnsw_results[name] = {
            "build_time_sec": build_time,
            "query_time_sec": search_time,
            "queries_per_sec": num_queries / search_time,
            "ms_per_query": search_time / num_queries * 1000,
            "recall_at_k": recall,
        }

        console.print(f"    Build: {build_time:.1f}s | Search: {num_queries / search_time:.0f} q/s | "
                      f"Recall@{k}: {recall:.1%}")

    results["hnsw"] = hnsw_results

    # Phase 4: Product Quantization
    console.print("\n[bold]Phase 4:[/bold] Product Quantization...")
    M_values = [dim // 4, dim // 8, dim // 16]
    pq_results = {}

    for M in M_values:
        if M < 4:
            continue
        name = f"PQ (M={M})"
        console.print(f"\n  [cyan]{name}[/cyan] — {M} bytes/vector (compression: {4*dim/M:.0f}×)")

        pq = ProductQuantizer(dim, M=M)

        # Train on subset
        train_size = min(num_vectors, 10000)
        pq.train(vectors[:train_size], n_iter=10)

        # Encode all vectors
        encode_start = time.perf_counter()
        codes = pq.encode(vectors)
        encode_time = time.perf_counter() - encode_start

        # ADC search
        start = time.perf_counter()
        pq_search_results = [pq.adc_scan(q, codes, k=k) for q in queries]
        search_time = time.perf_counter() - start

        recall = compute_recall(bf_results, pq_search_results, k)

        pq_results[name] = {
            "M": M,
            "bytes_per_vector": M,
            "compression_ratio": 4 * dim / M,
            "encode_time_sec": encode_time,
            "query_time_sec": search_time,
            "queries_per_sec": num_queries / search_time,
            "ms_per_query": search_time / num_queries * 1000,
            "recall_at_k": recall,
        }

        console.print(f"    Encode: {encode_time:.1f}s | Search: {num_queries / search_time:.0f} q/s | "
                      f"Recall@{k}: {recall:.1%}")

    results["pq"] = pq_results

    # Display results
    _display_results(results, k)

    # Save
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[dim]Results saved to {output}[/dim]")


def _display_results(results: dict, k: int):
    # HNSW results
    table = Table(title="🔍 HNSW Results", show_header=True, header_style="bold magenta")
    table.add_column("Config", style="cyan")
    table.add_column("Queries/sec", justify="right")
    table.add_column("ms/query", justify="right")
    table.add_column(f"Recall@{k}", justify="right")

    bf = results["brute_force"]
    table.add_row("Brute Force (baseline)", f"{bf['queries_per_sec']:,.0f}",
                  f"{bf['ms_per_query']:.1f}", "100%")

    for name, stats in results["hnsw"].items():
        table.add_row(name, f"{stats['queries_per_sec']:,.0f}",
                      f"{stats['ms_per_query']:.1f}", f"{stats['recall_at_k']:.1%}")
    console.print(table)

    # PQ results
    table = Table(title="📦 Product Quantization Results", show_header=True, header_style="bold magenta")
    table.add_column("Config", style="cyan")
    table.add_column("Bytes/vec", justify="right")
    table.add_column("Compression", justify="right")
    table.add_column("Queries/sec", justify="right")
    table.add_column(f"Recall@{k}", justify="right")

    for name, stats in results["pq"].items():
        table.add_row(name, str(stats["bytes_per_vector"]),
                      f"{stats['compression_ratio']:.0f}×",
                      f"{stats['queries_per_sec']:,.0f}", f"{stats['recall_at_k']:.1%}")
    console.print(table)


@main.command()
@click.option("-n", default=10000, help="Number of vectors")
@click.option("-d", default=128, help="Dimensionality")
def quick(n: int, d: int):
    """Quick benchmark with default settings."""
    vectors = generate_vectors(n, d)
    queries = generate_vectors(10, d)

    bf = BruteForceIndex(d, "cosine")
    for v in vectors:
        bf.add(v)

    hnsw = HNSWIndex(d, HNSWConfig(M=16, ef_construction=200, ef_search=100, metric="cosine"))
    for v in vectors:
        hnsw.add(v)

    bf_results = bf.batch_search(queries, k=10)
    hnsw_results = hnsw.batch_search(queries, k=10)

    recall = compute_recall(bf_results, hnsw_results, 10)
    console.print(f"Recall@10: {recall:.1%}")


if __name__ == "__main__":
    main()
