"""Shared benchmark utilities: metrics collection, result formatting, and base runner."""

import asyncio
import time
import json
import statistics
from dataclasses import dataclass, field, asdict
from typing import Optional
import yaml


@dataclass
class RequestResult:
    """Result of a single inference request."""
    ttft_ms: float  # Time to first token
    total_time_ms: float
    tokens_generated: int
    tokens_per_second: float
    error: Optional[str] = None


@dataclass
class ConcurrencyResult:
    """Aggregated results for a single concurrency level."""
    provider: str
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_tokens_per_sec: float
    avg_tokens_per_request: float


def percentile(data: list[float], p: int) -> float:
    """Calculate percentile from a sorted list."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = f + 1 if f + 1 < len(sorted_data) else f
    d = k - f
    return sorted_data[f] + d * (sorted_data[c] - sorted_data[f])


def aggregate_results(provider: str, concurrency: int, results: list[RequestResult]) -> ConcurrencyResult:
    """Aggregate individual request results into a concurrency-level summary."""
    successful = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]

    ttfts = [r.ttft_ms for r in successful]
    latencies = [r.total_time_ms for r in successful]
    tps_values = [r.tokens_per_second for r in successful]
    token_counts = [r.tokens_generated for r in successful]

    total_tokens = sum(token_counts)
    total_time_sec = max(latencies) / 1000 if latencies else 1
    # Throughput = total tokens generated across all concurrent requests / wall-clock time
    throughput = total_tokens / total_time_sec if total_time_sec > 0 else 0

    return ConcurrencyResult(
        provider=provider,
        concurrency=concurrency,
        total_requests=len(results),
        successful_requests=len(successful),
        failed_requests=len(failed),
        error_rate=len(failed) / len(results) if results else 0,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        latency_p99_ms=percentile(latencies, 99),
        throughput_tokens_per_sec=throughput,
        avg_tokens_per_request=statistics.mean(token_counts) if token_counts else 0,
    )


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_results(results: list[ConcurrencyResult], provider: str):
    """Save results to JSON file."""
    output = [asdict(r) for r in results]
    path = f"results/{provider}_results.json"
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {path}")
