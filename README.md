# 🦙 Llama Inference Benchmark: From Laptop to Production on AWS

**How to scale Meta's most popular open model — with data.**

Llama 3.1 8B is the most deployed open-source LLM (113M+ pulls on Ollama). This benchmark suite measures its inference performance across four deployment options at increasing concurrency, helping you choose the right path from prototype to production.

![Time to First Token — How Fast Does the User See a Response?](results/charts/ttft_comparison.png)

> At 50 concurrent requests, Ollama's TTFT is **680x slower** than vLLM. The data speaks for itself.

## Results

| Provider | TTFT P50 (1 user) | TTFT P50 (50 users) | Latency P95 (50 users) | Error Rate |
|----------|-------------------|---------------------|------------------------|------------|
| **Ollama** | 182ms | 155,482ms | 158,782ms | 0% |
| **vLLM (EC2)** | 44ms | 229ms | 10,829ms | 0% |
| **Bedrock** | 229ms | 347ms | 2,362ms | 0% |
| **SageMaker** | 8,552ms* | 10,394ms* | 10,553ms* | 0% |

*\*SageMaker TTFT reflects streaming chunk latency, not individual token latency. See [Methodology](#methodology) for details.*

## The Question This Answers

> "I built my app with Ollama and it works great. Now I have real users. What are my options on AWS, and what performance can I expect?"

## Providers Tested

| Provider | What It Is | Best For |
|----------|-----------|----------|
| **Ollama** | Self-hosted model runner (169K GitHub stars) | Dev, prototyping, single-user |
| **vLLM on EC2** | High-throughput inference engine on GPU | Max control, custom models, steady traffic |
| **Amazon Bedrock** | Serverless, pay-per-token API | Variable traffic, zero infra management |
| **SageMaker Endpoint** | Managed ML endpoint with autoscaling | Production MLOps, fine-tuned models |

## Methodology

Follows [NVIDIA's LLM benchmarking guide](https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html) and AWS best practices:

- **200 requests** per concurrency level (statistically significant)
- **5 warmup requests** before timing (eliminates cold-load bias)
- **3 prompt lengths** rotated — short, medium, long (simulates real traffic)
- **Streaming measurement** (real user experience, not batch)
- **`ignore_eos` enabled** for consistent output length across providers
- **Semaphore-controlled concurrency** (N active requests at all times, per NVIDIA GenAI-Perf)
- **Same model, same `max_tokens`** across all providers

### Metrics (per concurrency level)

| Metric | What It Measures |
|--------|-----------------|
| **TTFT** (P50/P95/P99) | Time to First Token — perceived responsiveness |
| **Latency** (P50/P95/P99) | End-to-end request time |
| **Throughput** | Aggregate tokens/second |
| **Error rate** | Timeouts, OOMs, HTTP errors |

> **Fairness note:** All providers run on dedicated GPU instances in the same VPC. Ollama runs on a `g5.xlarge` (A10G) — the same class of hardware as vLLM. All benchmarks are executed from a single runner instance over the same network. This gives every provider a level playing field.

> **SageMaker note:** SageMaker results use the `converse_stream` API which returns streaming chunks rather than individual tokens. The TTFT and throughput numbers are not directly comparable to the other three providers, which use OpenAI-compatible streaming APIs with per-token SSE events.

## Quick Start

### Option A: Full benchmark (deploy infrastructure + run all 4 providers)

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install -r requirements-cdk.txt

# 2. Bootstrap CDK (first time only)
cdk bootstrap

# 3. Deploy infrastructure (~15 min)
cdk deploy LlamaBenchmarkStack -c hf_token=YOUR_HF_TOKEN --outputs-file cdk-outputs.json

# 4. Wait ~15 min for GPU instances to download and load models

# 5. SSM into the runner instance
aws ssm start-session --target $(python3 -c "import json; print(json.load(open('cdk-outputs.json'))['LlamaBenchmarkStack']['RunnerInstanceId'])")

# 6. On the runner, update config and run benchmarks:
cd /tmp/bench
# Update config.yaml with OllamaPrivateIp and VllmPrivateIp from CDK outputs
python3 -m benchmarks.bench_ollama
python3 -m benchmarks.bench_bedrock
python3 -m benchmarks.bench_vllm
python3 -m benchmarks.bench_sagemaker
python3 analyze.py

# 7. Tear down immediately after (~$3-4/hr while running)
cdk destroy LlamaBenchmarkStack
```

### Option B: Run individual providers locally

```bash
pip install -r requirements.txt

# Run against local Ollama
python -m benchmarks.bench_ollama

# Run against Bedrock (needs AWS creds + model access)
python -m benchmarks.bench_bedrock

# Generate charts from existing results
python run_all.py --analyze-only
```

### Output

```
results/
├── ollama_results.json
├── vllm_results.json
├── bedrock_results.json
├── sagemaker_results.json
└── charts/
    ├── ttft_comparison.png           ← The money chart
    ├── latency_vs_concurrency.png
    ├── throughput_vs_concurrency.png
    └── error_rate_vs_concurrency.png
```

## Infrastructure (CDK)

The CDK stack deploys into a single VPC with private subnets:

| Resource | Instance | Purpose | ~Cost/hr |
|----------|----------|---------|----------|
| Runner | `t3.medium` | Runs benchmark scripts | $0.04 |
| Ollama | `g5.xlarge` (A10G, 24GB) | Serves Llama 3.1 8B via Ollama | $1.00 |
| vLLM | `g5.2xlarge` (A10G, 24GB) | Serves Llama 3.1 8B via vLLM | $1.21 |
| SageMaker | `ml.g5.2xlarge` | Managed Llama 3.1 8B endpoint (DJL/vLLM) | $1.52 |
| Bedrock | Serverless | Pay-per-token | ~$2-5 total |

Well-Architected compliance:
- Least-privilege IAM (scoped to specific resources)
- Private subnets, no public IPs
- Encrypted EBS and S3
- VPC endpoints for Bedrock, SageMaker, S3
- SSM for instance access (no SSH keys)
- `RemovalPolicy.DESTROY` on all resources for clean teardown

⚠️ **GPU instances cost ~$3-4/hr total while running. Tear down when done:**
```bash
cdk destroy LlamaBenchmarkStack
```

## Configuration

Edit `config.yaml`:

```yaml
model:
  name: "llama3.1:8b"
  bedrock_model_id: "us.meta.llama3-1-8b-instruct-v1:0"
  vllm_model: "meta-llama/Llama-3.1-8B-Instruct"

benchmark:
  concurrency_levels: [1, 5, 10, 25, 50]
  num_requests_per_level: 200
  warmup_requests: 5
  max_tokens: 256
  ignore_eos: true
```

## Decision Framework

```
┌─────────────────────────────────────────────────────────────┐
│  How many concurrent users/requests?                         │
├──────────────┬──────────────────────────────────────────────┤
│  1-5         │  Ollama is great. Stay with it.              │
├──────────────┼──────────────────────────────────────────────┤
│  5-25        │  Consider vLLM on EC2 or Bedrock             │
├──────────────┼──────────────────────────────────────────────┤
│  25+         │  Bedrock (variable) or SageMaker (steady)    │
└──────────────┴──────────────────────────────────────────────┘

Need fine-tuned model?     → SageMaker
Need zero infra mgmt?      → Bedrock
Need max throughput/$?     → vLLM on EC2
Need autoscaling?          → SageMaker or Bedrock
```

## Repo Structure

```
llama-inference-benchmark/
├── config.yaml              # Benchmark parameters
├── requirements.txt         # Runtime dependencies
├── requirements-cdk.txt     # CDK/infra dependencies
├── run_all.py               # Orchestrator (all providers + charts)
├── analyze.py               # Chart generation
├── benchmarks/
│   ├── common.py            # Shared metrics & utilities
│   ├── bench_ollama.py
│   ├── bench_vllm.py
│   ├── bench_bedrock.py
│   └── bench_sagemaker.py
├── infra/
│   ├── app.py               # CDK app entrypoint
│   └── stack.py             # CDK stack
└── results/                 # Generated after running
```

## Prerequisites

Before deploying, you need:

1. **Python 3.10+** — [python.org/downloads](https://www.python.org/downloads/)
2. **Node.js 18+** — required for the CDK CLI. [nodejs.org](https://nodejs.org/)
3. **AWS CDK CLI** — install with `npm install -g aws-cdk`
4. **AWS CLI** configured with credentials that have permissions for EC2, SageMaker, S3, IAM, CloudFormation, and Bedrock. Run `aws sts get-caller-identity` to verify.
5. **CDK bootstrapped** in your target account/region — run `cdk bootstrap` once
6. **HuggingFace account + token:**
   - Accept the [Llama 3.1 8B Instruct license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) on HuggingFace
   - Create a read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - Pass it at deploy time: `cdk deploy -c hf_token=hf_your_token_here`
7. **Bedrock model access** — enable Llama 3.1 8B Instruct in the [Bedrock console](https://console.aws.amazon.com/bedrock/home#/modelaccess)
8. **SageMaker quota** — verify you have at least 1x `ml.g5.2xlarge` for endpoint usage (check [Service Quotas](https://console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas))
9. **EC2 quota** — verify you have capacity for `g5.xlarge` and `g5.2xlarge` in your target region

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| Ollama returns connection refused | Model still downloading or service not started | Wait 10-15 min after deploy. SSM into the Ollama instance and run `systemctl status ollama` |
| Bedrock returns `ValidationException` | Bedrock now requires inference profile IDs | Use `us.meta.llama3-1-8b-instruct-v1:0` (not `meta.llama3-1-8b-instruct-v1:0`) |
| SageMaker `ResourceLimitExceeded` | No quota for `ml.g5.2xlarge` endpoints | Request quota increase in [Service Quotas console](https://console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas) |
| SageMaker health check failed | Missing HuggingFace token | Ensure you passed `-c hf_token=YOUR_TOKEN` during `cdk deploy` |
| vLLM not responding | Model still downloading (~5 min) or `python` vs `python3` | SSM in and check `tail /tmp/vllm.log` |
| CDK deploy fails on AMI lookup | Insufficient IAM permissions | Ensure your user has `ec2:DescribeImages` and `ec2:DescribeAvailabilityZones` |

## Contributing

PRs welcome — especially for additional providers (Inferentia, TensorRT-LLM, EKS).

## License

MIT

---

*We chose Llama 3.1 8B — the most deployed open model — because it's what people actually run. The concurrency behavior demonstrated here applies to any model; the architectural differences between serving options are model-agnostic.*

*Built with ❤️ for the open-source LLM community. Thanks to Meta for making Llama openly available.*
