#!/usr/bin/env python3
"""CDK app entrypoint for the Llama benchmark infrastructure."""

import os
import sys
import aws_cdk as cdk
import yaml

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from infra.stack import LlamaBenchmarkStack

# Use region from config.yaml, falling back to AWS_DEFAULT_REGION or us-east-1
config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
with open(config_path) as f:
    config = yaml.safe_load(f)

region = config.get("aws", {}).get("region", os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))

app = cdk.App()
LlamaBenchmarkStack(app, "LlamaBenchmarkStack",
    env=cdk.Environment(region=region, account=os.environ.get("CDK_DEFAULT_ACCOUNT")),
)
app.synth()
