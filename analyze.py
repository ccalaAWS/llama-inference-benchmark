"""Analyze benchmark results and generate comparison visualizations for the blog."""

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = "results"
OUTPUT_DIR = "results/charts"
PROVIDERS = ["ollama", "vllm", "bedrock", "sagemaker"]
COLORS = {"ollama": "#E74C3C", "vllm": "#3498DB", "bedrock": "#F39C12", "sagemaker": "#27AE60"}
LABELS = {"ollama": "Ollama", "vllm": "vLLM (EC2)", "bedrock": "Bedrock", "sagemaker": "SageMaker"}


def load_all_results() -> pd.DataFrame:
    """Load all provider results into a single DataFrame."""
    frames = []
    for provider in PROVIDERS:
        path = f"{RESULTS_DIR}/{provider}_results.json"
        if not os.path.exists(path):
            print(f"  ⚠ Skipping {provider} (no results file)")
            continue
        with open(path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No result files found. Run benchmarks first.")
    return pd.concat(frames, ignore_index=True)


def plot_latency_vs_concurrency(df: pd.DataFrame):
    """P95 latency vs concurrency level — the money chart showing Ollama degradation."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for provider in df["provider"].unique():
        subset = df[df["provider"] == provider]
        ax.plot(subset["concurrency"], subset["latency_p95_ms"],
                marker="o", linewidth=2, color=COLORS.get(provider, "#999"),
                label=LABELS.get(provider, provider))

    ax.set_xlabel("Concurrent Requests", fontsize=12)
    ax.set_ylabel("P95 Latency (ms)", fontsize=12)
    ax.set_title("P95 Latency vs Concurrency — Scaling Behavior", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/latency_vs_concurrency.png", dpi=150)
    print("  ✓ latency_vs_concurrency.png")


def plot_throughput_vs_concurrency(df: pd.DataFrame):
    """Total throughput (tokens/sec) vs concurrency."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for provider in df["provider"].unique():
        subset = df[df["provider"] == provider]
        ax.plot(subset["concurrency"], subset["throughput_tokens_per_sec"],
                marker="s", linewidth=2, color=COLORS.get(provider, "#999"),
                label=LABELS.get(provider, provider))

    ax.set_xlabel("Concurrent Requests", fontsize=12)
    ax.set_ylabel("Throughput (tokens/sec)", fontsize=12)
    ax.set_title("Throughput Scaling — Who Handles the Load?", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/throughput_vs_concurrency.png", dpi=150)
    print("  ✓ throughput_vs_concurrency.png")


def plot_error_rate(df: pd.DataFrame):
    """Error rate vs concurrency — shows Ollama falling over."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for provider in df["provider"].unique():
        subset = df[df["provider"] == provider]
        ax.plot(subset["concurrency"], subset["error_rate"] * 100,
                marker="^", linewidth=2, color=COLORS.get(provider, "#999"),
                label=LABELS.get(provider, provider))

    ax.set_xlabel("Concurrent Requests", fontsize=12)
    ax.set_ylabel("Error Rate (%)", fontsize=12)
    ax.set_title("Error Rate vs Concurrency — Reliability Under Load", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/error_rate_vs_concurrency.png", dpi=150)
    print("  ✓ error_rate_vs_concurrency.png")


def plot_ttft_comparison(df: pd.DataFrame):
    """Time to First Token P50 — user-perceived responsiveness."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for provider in df["provider"].unique():
        subset = df[df["provider"] == provider]
        ax.plot(subset["concurrency"], subset["ttft_p50_ms"],
                marker="D", linewidth=2, color=COLORS.get(provider, "#999"),
                label=LABELS.get(provider, provider))

    ax.set_xlabel("Concurrent Requests", fontsize=12)
    ax.set_ylabel("Time to First Token P50 (ms)", fontsize=12)
    ax.set_title("Time to First Token — How Fast Does the User See a Response?", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/ttft_comparison.png", dpi=150)
    print("  ✓ ttft_comparison.png")


def generate_summary_table(df: pd.DataFrame):
    """Generate a markdown summary table for the blog."""
    # Pick concurrency=25 as the "production-realistic" comparison point
    target = 25
    subset = df[df["concurrency"] == target]
    if subset.empty:
        target = df["concurrency"].max()
        subset = df[df["concurrency"] == target]

    table = f"\n## Comparison at {target} Concurrent Requests\n\n"
    table += "| Provider | TTFT P50 | Latency P95 | Throughput | Error Rate |\n"
    table += "|----------|----------|-------------|------------|------------|\n"
    for _, row in subset.iterrows():
        table += (f"| {LABELS.get(row['provider'], row['provider'])} | "
                  f"{row['ttft_p50_ms']:.0f}ms | "
                  f"{row['latency_p95_ms']:.0f}ms | "
                  f"{row['throughput_tokens_per_sec']:.0f} tok/s | "
                  f"{row['error_rate']:.1%} |\n")

    path = f"{RESULTS_DIR}/summary.md"
    with open(path, "w") as f:
        f.write(table)
    print(f"  ✓ summary.md")
    print(table)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading results...")
    df = load_all_results()
    print(f"  Found data for: {', '.join(df['provider'].unique())}\n")

    print("Generating charts...")
    plot_latency_vs_concurrency(df)
    plot_throughput_vs_concurrency(df)
    plot_error_rate(df)
    plot_ttft_comparison(df)

    print("\nGenerating summary table...")
    generate_summary_table(df)

    print(f"\n{'='*60}")
    print(f"  All charts saved to {OUTPUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
