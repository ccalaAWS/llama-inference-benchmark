"""CDK stack for Llama inference benchmark infrastructure.

Deploys:
1. EC2 benchmark runner (pulls code from S3, runs all benchmarks)
2. EC2 instance with Ollama serving Llama 3.1 8B (GPU)
3. EC2 instance with vLLM serving Llama 3.1 8B (GPU)
4. SageMaker real-time endpoint with Llama 3.1 8B
5. VPC endpoints for private connectivity to AWS services

Follows AWS Well-Architected best practices:
- Least-privilege IAM (scoped to specific resources)
- Private subnet placement (no public IPs)
- Encrypted storage (EBS, S3)
- VPC endpoints (no public internet for AWS API calls)
- SSM for instance access (no SSH keys)
- Removal policies for clean teardown
"""

from aws_cdk import (
    Stack, CfnOutput, RemovalPolicy,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
    aws_s3 as s3,
    aws_s3_deployment as s3deploy,
)
from constructs import Construct
import os

DJL_IMAGE_TAG = "0.36.0-lmi24.0.0-cu129"


class LlamaBenchmarkStack(Stack):
    def __init__(self, scope: Construct, id: str, **kwargs):
        super().__init__(scope, id, **kwargs)

        region = Stack.of(self).region
        account = Stack.of(self).account
        hf_token = self.node.try_get_context("hf_token") or ""

        # --- VPC ---
        vpc = ec2.Vpc(self, "BenchVpc",
            nat_gateways=1,
            # Use AZs b and c to avoid GPU capacity issues common in us-east-1a
            # If deploying in a different region, update or remove this line
            # GPU capacity varies by AZ. If deploy fails with capacity errors,
            # change these to AZs with available g5 instances in your region.
            # Check: aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=g5.2xlarge
            availability_zones=["us-east-1c", "us-east-1f"],
            subnet_configuration=[
                ec2.SubnetConfiguration(name="Private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS, cidr_mask=24),
                ec2.SubnetConfiguration(name="Public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24),
            ],
        )

        vpc.add_interface_endpoint("BedrockEndpoint",
            service=ec2.InterfaceVpcEndpointAwsService("bedrock-runtime"))
        vpc.add_interface_endpoint("SageMakerRuntimeEndpoint",
            service=ec2.InterfaceVpcEndpointAwsService("sagemaker.runtime"))
        vpc.add_gateway_endpoint("S3Endpoint",
            service=ec2.GatewayVpcEndpointAwsService.S3)

        # --- Shared: Deep Learning AMI for GPU instances ---
        gpu_ami = ec2.MachineImage.lookup(
            name="Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.*Ubuntu 22.04*",
            owners=["amazon"],
        )

        # --- S3 Bucket for benchmark code ---
        code_bucket = s3.Bucket(self, "BenchCodeBucket",
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        s3deploy.BucketDeployment(self, "DeployBenchCode",
            sources=[s3deploy.Source.asset(
                os.path.join(os.path.dirname(__file__), ".."),
                exclude=["infra", "cdk.out", "cdk.json", "node_modules", "__pycache__", ".git", "results", ".venv", "venv", "*.pyc"],
            )],
            destination_bucket=code_bucket,
            destination_key_prefix="bench",
        )

        # --- EC2 for Ollama (GPU instance, private subnet) ---
        ollama_role = iam.Role(self, "OllamaRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        ollama_sg = ec2.SecurityGroup(self, "OllamaSG", vpc=vpc, allow_all_outbound=True)
        ollama_sg.add_ingress_rule(ec2.Peer.ipv4(vpc.vpc_cidr_block), ec2.Port.tcp(11434), "Ollama API from within VPC")

        # FIX: Set HOME, configure systemd to bind 0.0.0.0, wait for model pull
        ollama_user_data = ec2.UserData.for_linux()
        ollama_user_data.add_commands(
            "#!/bin/bash",
            "set -ex",
            "export HOME=/root",
            # Wait for NAT gateway route to propagate before downloading
            "for i in $(seq 1 30); do curl -sf --max-time 5 https://ollama.com > /dev/null && break; echo 'Waiting for network...'; sleep 10; done",
            "curl -fsSL https://ollama.com/install.sh | sh",
            # Configure Ollama systemd service to listen on all interfaces
            # Runs as root for simplicity on this ephemeral benchmark instance.
            # For production, configure OLLAMA_MODELS for the ollama user instead.
            "mkdir -p /etc/systemd/system/ollama.service.d",
            "cat > /etc/systemd/system/ollama.service.d/override.conf << 'EOF'",
            "[Service]",
            "User=root",
            "Group=root",
            "Environment=OLLAMA_HOST=0.0.0.0",
            "EOF",
            "systemctl daemon-reload",
            "systemctl enable ollama",
            "systemctl start ollama",
            "sleep 10",
            "ollama pull llama3.1:8b",
        )

        ollama_instance = ec2.Instance(self, "OllamaInstance",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            instance_type=ec2.InstanceType("g5.xlarge"),
            machine_image=gpu_ami,
            role=ollama_role,
            security_group=ollama_sg,
            user_data=ollama_user_data,
            block_devices=[ec2.BlockDevice(
                device_name="/dev/sda1",
                volume=ec2.BlockDeviceVolume.ebs(100,
                    volume_type=ec2.EbsDeviceVolumeType.GP3,
                    encrypted=True,
                ),
            )],
        )

        # --- EC2 for vLLM (private subnet) ---
        vllm_role = iam.Role(self, "VllmRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        vllm_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[code_bucket.bucket_arn, f"{code_bucket.bucket_arn}/*"],
        ))

        vllm_sg = ec2.SecurityGroup(self, "VllmSG", vpc=vpc, allow_all_outbound=True)
        vllm_sg.add_ingress_rule(ec2.Peer.ipv4(vpc.vpc_cidr_block), ec2.Port.tcp(8000), "vLLM API from within VPC")

        # FIX: Use python3, add HF_TOKEN, bind to 0.0.0.0
        vllm_user_data = ec2.UserData.for_linux()
        vllm_user_data.add_commands(
            "#!/bin/bash",
            "set -ex",
            "export HOME=/root",
            f"export HF_TOKEN={hf_token}",
            "pip3 install vllm",
            f"HF_TOKEN={hf_token} nohup python3 -m vllm.entrypoints.openai.api_server "
            "--model meta-llama/Llama-3.1-8B-Instruct "
            "--tensor-parallel-size 1 "
            "--max-model-len 4096 "
            "--host 0.0.0.0 "
            "--port 8000 > /tmp/vllm.log 2>&1 &",
        )

        vllm_instance = ec2.Instance(self, "VllmInstance",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            instance_type=ec2.InstanceType("g5.2xlarge"),
            machine_image=gpu_ami,
            role=vllm_role,
            security_group=vllm_sg,
            user_data=vllm_user_data,
            block_devices=[ec2.BlockDevice(
                device_name="/dev/sda1",
                volume=ec2.BlockDeviceVolume.ebs(200,
                    volume_type=ec2.EbsDeviceVolumeType.GP3,
                    encrypted=True,
                ),
            )],
        )

        # --- SageMaker Endpoint ---
        djl_image = f"763104351884.dkr.ecr.{region}.amazonaws.com/djl-inference:{DJL_IMAGE_TAG}"

        sm_role = iam.Role(self, "SageMakerRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
        )
        sm_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=["arn:aws:s3:::jumpstart-cache-prod-*", "arn:aws:s3:::jumpstart-cache-prod-*/*"],
        ))
        sm_role.add_to_policy(iam.PolicyStatement(
            actions=["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
            resources=["*"],
        ))
        sm_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[f"arn:aws:logs:{region}:{account}:*"],
        ))
        sm_role.add_to_policy(iam.PolicyStatement(
            actions=["cloudwatch:PutMetricData"],
            resources=["*"],
            conditions={"StringEquals": {"cloudwatch:namespace": "/aws/sagemaker/Endpoints"}},
        ))

        model = sagemaker.CfnModel(self, "LlamaModel",
            execution_role_arn=sm_role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=djl_image,
                environment={
                    "HF_MODEL_ID": "meta-llama/Llama-3.1-8B-Instruct",
                    "HF_TOKEN": hf_token,
                    "OPTION_ROLLING_BATCH": "vllm",
                    "OPTION_MAX_MODEL_LEN": "4096",
                    "OPTION_TENSOR_PARALLEL_DEGREE": "max",
                    "OPTION_DTYPE": "fp16",
                },
            ),
        )
        model.apply_removal_policy(RemovalPolicy.DESTROY)
        model.node.add_dependency(sm_role)

        endpoint_config = sagemaker.CfnEndpointConfig(self, "LlamaEndpointConfig",
            production_variants=[sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                variant_name="primary",
                model_name=model.attr_model_name,
                instance_type="ml.g5.2xlarge",
                initial_instance_count=1,
            )],
        )
        endpoint_config.apply_removal_policy(RemovalPolicy.DESTROY)

        endpoint = sagemaker.CfnEndpoint(self, "LlamaEndpoint",
            endpoint_config_name=endpoint_config.attr_endpoint_config_name,
        )
        endpoint.apply_removal_policy(RemovalPolicy.DESTROY)

        # --- EC2 Benchmark Runner ---
        runner_sg = ec2.SecurityGroup(self, "RunnerSG", vpc=vpc, allow_all_outbound=True)

        runner_role = iam.Role(self, "RunnerRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        code_bucket.grant_read_write(runner_role)
        # FIX: Use wildcard resource for Bedrock (CDK token in ARN doesn't resolve at synth)
        runner_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
            resources=["*"],
        ))
        runner_role.add_to_policy(iam.PolicyStatement(
            actions=["sagemaker:InvokeEndpoint"],
            resources=[f"arn:aws:sagemaker:{region}:{account}:endpoint/*"],
        ))

        # FIX: Install pandas, create results dir
        runner_user_data = ec2.UserData.for_linux()
        runner_user_data.add_commands(
            "#!/bin/bash",
            "set -ex",
            "yum install -y python3-pip",
            "pip3 install aiohttp pyyaml boto3 matplotlib numpy pandas",
            f"aws s3 cp s3://{code_bucket.bucket_name}/bench/ /home/ssm-user/benchmark/ --recursive",
            "mkdir -p /home/ssm-user/benchmark/results/charts",
        )

        runner_instance = ec2.Instance(self, "RunnerInstance",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            instance_type=ec2.InstanceType("t3.medium"),
            machine_image=ec2.MachineImage.latest_amazon_linux2023(),
            role=runner_role,
            security_group=runner_sg,
            user_data=runner_user_data,
            block_devices=[ec2.BlockDevice(
                device_name="/dev/xvda",
                volume=ec2.BlockDeviceVolume.ebs(20,
                    volume_type=ec2.EbsDeviceVolumeType.GP3,
                    encrypted=True,
                ),
            )],
        )

        # --- Outputs ---
        CfnOutput(self, "CodeBucketName", value=code_bucket.bucket_name)
        CfnOutput(self, "RunnerInstanceId", value=runner_instance.instance_id)
        CfnOutput(self, "OllamaInstanceId", value=ollama_instance.instance_id)
        CfnOutput(self, "OllamaPrivateIp", value=ollama_instance.instance_private_ip)
        CfnOutput(self, "VllmInstanceId", value=vllm_instance.instance_id)
        CfnOutput(self, "VllmPrivateIp", value=vllm_instance.instance_private_ip)
        CfnOutput(self, "SageMakerEndpointName", value=endpoint.attr_endpoint_name)
