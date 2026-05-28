"""Benchmark SageMaker real-time endpoint (Llama) at increasing concurrency levels."""

import asyncio
import time
import json
import boto3
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor
from benchmarks.common import (
    RequestResult, ConcurrencyResult, aggregate_results, load_config, save_results
)

PROVIDER = "sagemaker"


def send_request_sync(client, endpoint_name: str, prompt: str, max_tokens: int) -> RequestResult:
    """Send a single streaming request to a SageMaker endpoint."""
    start = time.perf_counter()
    ttft = None
    tokens = 0

    payload = json.dumps({
        "inputs": f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        "parameters": {"max_new_tokens": max_tokens, "do_sample": False},
    })

    try:
        response = client.invoke_endpoint_with_response_stream(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Body=payload,
        )

        for event in response["Body"]:
            chunk = event.get("PayloadPart", {}).get("Bytes", b"")
            if chunk:
                if ttft is None:
                    ttft = (time.perf_counter() - start) * 1000
                # Each payload chunk from TGI/vLLM on SageMaker contains token(s)
                try:
                    decoded = json.loads(chunk.decode())
                    token_text = decoded.get("token", {}).get("text", "")
                    if token_text:
                        tokens += 1
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # Some endpoints stream raw text chunks
                    tokens += 1

    except Exception as e:
        return RequestResult(0, 0, 0, 0, error=str(e)[:200])

    total_ms = (time.perf_counter() - start) * 1000
    tps = (tokens / (total_ms / 1000)) if total_ms > 0 else 0
    return RequestResult(ttft_ms=ttft or 0, total_time_ms=total_ms, tokens_generated=tokens, tokens_per_second=tps)


async def run_concurrency_level(config: dict, concurrency: int) -> ConcurrencyResult:
    """Run N concurrent requests against SageMaker endpoint."""
    region = config["aws"]["region"]
    endpoint_name = config["model"]["sagemaker_endpoint"]
    num_requests = config["benchmark"]["num_requests_per_level"]
    prompts = config["benchmark"]["prompts"]
    max_tokens = config["benchmark"]["max_tokens"]

    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor(max_workers=concurrency)

    # Warmup
    warmup_client = boto3.client("sagemaker-runtime", region_name=region,
        config=Config(retries={"max_attempts": 3, "mode": "adaptive"}))
    for _ in range(config["benchmark"].get("warmup_requests", 5)):
        send_request_sync(warmup_client, endpoint_name, "Hi", 10)

    def make_request(prompt):
        client = boto3.client("sagemaker-runtime", region_name=region,
            config=Config(retries={"max_attempts": 3, "mode": "adaptive"}))
        return send_request_sync(client, endpoint_name, prompt, max_tokens)

    tasks = [loop.run_in_executor(executor, make_request, prompts[i % len(prompts)]) for i in range(num_requests)]
    results = await asyncio.gather(*tasks)
    executor.shutdown(wait=False)

    return aggregate_results(PROVIDER, concurrency, results)


async def main():
    config = load_config()
    concurrency_levels = config["benchmark"]["concurrency_levels"]
    all_results = []

    print(f"{'='*60}")
    print(f"  SAGEMAKER BENCHMARK - {config['model']['sagemaker_endpoint']}")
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
