"""Generate benchmark charts for Vectron."""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def generate_recall_vs_speed_chart(results: dict, output_dir: str):
    """Scatter plot: recall@k vs queries/sec (trade-off curve)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Brute force point
    bf = results["brute_force"]
    ax.scatter(bf["queries_per_sec"], 1.0, s=200, marker="*", c="#e74c3c",
               zorder=5, label="Brute Force (100% recall)", edgecolors="black")

    # HNSW points
    colors = ["#3498db", "#2ecc71", "#9b59b6"]
    for i, (name, stats) in enumerate(results["hnsw"].items()):
        ax.scatter(stats["queries_per_sec"], stats["recall_at_k"],
                   s=150, marker="o", c=colors[i % len(colors)],
                   zorder=5, label=name, edgecolors="black")

    # PQ points
    pq_colors = ["#f39c12", "#e67e22", "#d35400"]
    for i, (name, stats) in enumerate(results["pq"].items()):
        ax.scatter(stats["queries_per_sec"], stats["recall_at_k"],
                   s=150, marker="D", c=pq_colors[i % len(pq_colors)],
                   zorder=5, label=name, edgecolors="black")

    ax.set_xlabel("Queries per Second", fontsize=12)
    ax.set_ylabel(f"Recall@{results['config']['k']}", fontsize=12)
    ax.set_title("Vectron: Recall vs Speed Trade-off", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "recall_vs_speed.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ recall_vs_speed.png")


def generate_throughput_chart(results: dict, output_dir: str):
    """Bar chart: throughput comparison."""
    fig, ax = plt.subplots(figsize=(10, 5))

    names = ["Brute Force"]
    qps = [results["brute_force"]["queries_per_sec"]]

    for name, stats in results["hnsw"].items():
        names.append(name)
        qps.append(stats["queries_per_sec"])

    colors = ["#e74c3c"] + ["#3498db"] * len(results["hnsw"])
    bars = ax.bar(range(len(names)), qps, color=colors, width=0.5, edgecolor="white")

    for bar, val in zip(bars, qps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(qps) * 0.02,
                f"{val:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Queries per Second", fontsize=12)
    ax.set_title("Vectron: Query Throughput", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "throughput.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ throughput.png")


def generate_compression_chart(results: dict, output_dir: str):
    """Bar chart: PQ compression vs recall trade-off."""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    pq = results["pq"]
    names = list(pq.keys())
    recalls = [pq[n]["recall_at_k"] * 100 for n in names]
    compressions = [pq[n]["compression_ratio"] for n in names]

    x = np.arange(len(names))

    bars1 = ax1.bar(x - 0.2, recalls, 0.35, label="Recall@k (%)", color="#3498db", edgecolor="white")
    ax1.set_ylabel("Recall (%)", color="#3498db", fontsize=12)
    ax1.set_ylim(0, 105)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + 0.2, compressions, 0.35, label="Compression Ratio", color="#2ecc71", edgecolor="white")
    ax2.set_ylabel("Compression Ratio (×)", color="#2ecc71", fontsize=12)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_title("Product Quantization: Compression vs Recall", fontsize=14, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    ax1.spines["top"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pq_compression.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ pq_compression.png")


def main():
    results_path = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/results.json"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "docs/images"
    os.makedirs(output_dir, exist_ok=True)

    print("Generating Vectron benchmark charts...")
    results = load_results(results_path)

    generate_recall_vs_speed_chart(results, output_dir)
    generate_throughput_chart(results, output_dir)
    generate_compression_chart(results, output_dir)
    print(f"\nAll charts saved to {output_dir}/")


if __name__ == "__main__":
    main()
