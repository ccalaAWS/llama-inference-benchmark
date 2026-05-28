#!/usr/bin/env python3
"""Run all benchmarks in sequence and generate the analysis report.

Usage:
    python run_all.py                    # Run all providers
    python run_all.py --providers ollama vllm  # Run specific providers
    python run_all.py --analyze-only     # Skip benchmarks, just regenerate charts
"""

import argparse
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


async def run_benchmark(provider: str):
    """Import and run a single provider benchmark."""
    print(f"\n{'='*60}")
    print(f"  Starting {provider.upper()} benchmark...")
    print(f"{'='*60}\n")

    if provider == "ollama":
        from benchmarks.bench_ollama import main
    elif provider == "vllm":
        from benchmarks.bench_vllm import main
    elif provider == "bedrock":
        from benchmarks.bench_bedrock import main
    elif provider == "sagemaker":
        from benchmarks.bench_sagemaker import main
    else:
        print(f"Unknown provider: {provider}")
        return

    await main()


def run_analysis():
    """Run the analysis script to generate charts."""
    print(f"\n{'='*60}")
    print(f"  Generating analysis and charts...")
    print(f"{'='*60}\n")
    from analyze import main
    main()


async def main():
    parser = argparse.ArgumentParser(description="Llama Inference Benchmark Suite")
    parser.add_argument("--providers", nargs="+", default=["ollama", "vllm", "bedrock", "sagemaker"],
                        choices=["ollama", "vllm", "bedrock", "sagemaker"],
                        help="Providers to benchmark")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Skip benchmarks, only regenerate charts from existing results")
    args = parser.parse_args()

    if not args.analyze_only:
        for provider in args.providers:
            try:
                await run_benchmark(provider)
            except Exception as e:
                print(f"\n  ✗ {provider} benchmark failed: {e}")
                print(f"    Continuing with next provider...\n")

    run_analysis()

    print(f"\n{'='*60}")
    print(f"  BENCHMARK COMPLETE")
    print(f"  Results: results/")
    print(f"  Charts:  results/charts/")
    print(f"  Summary: results/summary.md")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    asyncio.run(main())
