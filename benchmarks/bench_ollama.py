"""Benchmark Ollama at increasing concurrency levels via its OpenAI-compatible API."""

import asyncio
import time
import aiohttp
from benchmarks.common import (
    RequestResult, ConcurrencyResult, aggregate_results, load_config, save_results
)

PROVIDER = "ollama"


async def send_request(session: aiohttp.ClientSession, url: str, payload: dict, timeout: int) -> RequestResult:
    """Send a single streaming request to Ollama and measure timing."""
    start = time.perf_counter()
    ttft = None
    tokens = 0

    try:
        async with session.post(
            f"{url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(0, 0, 0, 0, error=f"HTTP {resp.status}: {body[:200]}")

            async for line in resp.content:
                decoded = line.decode().strip()
                if not decoded.startswith("data: "):
                    continue
                data = decoded[6:]
                if data == "[DONE]":
                    break
                if ttft is None:
                    ttft = (time.perf_counter() - start) * 1000
                tokens += 1

    except asyncio.TimeoutError:
        return RequestResult(0, 0, 0, 0, error="timeout")
    except Exception as e:
        return RequestResult(0, 0, 0, 0, error=str(e)[:200])

    total_ms = (time.perf_counter() - start) * 1000
    tps = (tokens / (total_ms / 1000)) if total_ms > 0 else 0
    return RequestResult(ttft_ms=ttft or 0, total_time_ms=total_ms, tokens_generated=tokens, tokens_per_second=tps)


async def run_concurrency_level(config: dict, concurrency: int) -> ConcurrencyResult:
    """Run N concurrent requests against Ollama."""
    url = config["endpoints"]["ollama"]
    num_requests = config["benchmark"]["num_requests_per_level"]
    timeout = config["benchmark"]["timeout_seconds"]
    prompts = config["benchmark"]["prompts"]
    max_tokens = config["benchmark"]["max_tokens"]

    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(session, prompt):
        payload = {
            "model": config["model"]["name"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "options": {"num_predict": max_tokens, "stop": []},  # ignore EOS for consistent measurement
        }
        async with semaphore:
            return await send_request(session, url, payload, timeout)

    async with aiohttp.ClientSession() as session:
        # Warmup: prime the model so it's loaded and hot
        warmup_count = config["benchmark"].get("warmup_requests", 5)
        for _ in range(warmup_count):
            await send_request(session, url, {
                "model": config["model"]["name"],
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10, "stream": True,
            }, timeout)

        # Actual benchmark: rotate through prompts
        tasks = [bounded_request(session, prompts[i % len(prompts)]) for i in range(num_requests)]
        results = await asyncio.gather(*tasks)

    return aggregate_results(PROVIDER, concurrency, results)


async def main():
    config = load_config()
    concurrency_levels = config["benchmark"]["concurrency_levels"]
    all_results = []

    print(f"{'='*60}")
    print(f"  OLLAMA BENCHMARK - {config['model']['name']}")
    print(f"{'='*60}")

    for level in concurrency_levels:
        print(f"\n▶ Concurrency: {level}")
        result = await run_concurrency_level(config, level)
        all_results.append(result)
        print(f"  Success: {result.successful_requests}/{result.total_requests} | "
              f"TTFT P50: {result.ttft_p50_ms:.0f}ms | "
              f"Latency P95: {result.latency_p95_ms:.0f}ms | "
              f"Throughput: {result.throughput_tokens_per_sec:.1f} tok/s | "
              f"Errors: {result.error_rate:.1%}")

    save_results(all_results, PROVIDER)


if __name__ == "__main__":
    asyncio.run(main())
