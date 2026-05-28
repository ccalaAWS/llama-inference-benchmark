
## Comparison at 25 Concurrent Requests

| Provider | TTFT P50 | Latency P95 | Throughput | Error Rate |
|----------|----------|-------------|------------|------------|
| Ollama | 75991ms | 79286ms | 640 tok/s | 0.0% |
| vLLM (EC2) | 180ms | 9825ms | 5230 tok/s | 0.0% |
| Bedrock | 241ms | 1342ms | 322 tok/s | 0.0% |
| SageMaker | 9573ms | 9731ms | 0 tok/s | 0.0% |
