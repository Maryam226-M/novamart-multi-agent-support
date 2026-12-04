"""
create_kbs.py - create the three NovaMart Knowledge Bases on the S3 Vectors
bucket/indexes made by the CloudFormation stack, then sync each data source.

Run from the project root:   python create_kbs.py
Safe to re-run: existing KBs / data sources are reused.
"""
import json
import time

import boto3
from botocore.exceptions import ClientError

import config

REGION = config.AWS_REGION
ACCOUNT = config.ACCOUNT_ID
POLICY_BUCKET = config.POLICY_BUCKET
VECTOR_BUCKET = config.VECTOR_BUCKET if hasattr(config, "VECTOR_BUCKET") \
    else f"udacity-agentcore-vectors-{ACCOUNT}-72484ce0"
EMBED_MODEL_ARN = (f"arn:aws:bedrock:{REGION}::foundation-model/"
                   "amazon.titan-embed-text-v2:0")
ROLE_NAME = "NovaMartKnowledgeBaseRole"

KBS = [
    ("Returns",  "novamart-returns-policy-kb",  "policies/returns/",  "returns-policy-index"),
    ("Shipping", "novamart-shipping-policy-kb", "policies/shipping/", "shipping-policy-index"),
    ("Warranty", "novamart-warranty-policy-kb", "policies/warranty/", "warranty-policy-index"),
]

iam = boto3.client("iam", region_name=REGION)
agent = boto3.client("bedrock-agent", region_name=REGION)


def ensure_role() -> str:
    """Create (or reuse) a service role Bedrock can assume for the KBs."""
    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "bedrock.amazonaws.com"},
            "Action": "sts:AssumeRole",
            "Condition": {"StringEquals": {"aws:SourceAccount": ACCOUNT}},
        }],
    }
    try:
        role = iam.create_role(RoleName=ROLE_NAME,
                               AssumeRolePolicyDocument=json.dumps(trust))
        print(f"Created role {ROLE_NAME}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
        role = iam.get_role(RoleName=ROLE_NAME)
        print(f"Reusing role {ROLE_NAME}")

    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow",
             "Action": ["s3:GetObject", "s3:ListBucket"],
             "Resource": [f"arn:aws:s3:::{POLICY_BUCKET}",
                          f"arn:aws:s3:::{POLICY_BUCKET}/*"]},
            {"Effect": "Allow",
             "Action": "s3vectors:*",
             "Resource": [f"arn:aws:s3vectors:{REGION}:{ACCOUNT}:bucket/{VECTOR_BUCKET}",
                          f"arn:aws:s3vectors:{REGION}:{ACCOUNT}:bucket/{VECTOR_BUCKET}/index/*"]},
            {"Effect": "Allow",
             "Action": "bedrock:InvokeModel",
             "Resource": EMBED_MODEL_ARN},
        ],
    }
    iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="NovaMartKBAccess",
                        PolicyDocument=json.dumps(policy))
    time.sleep(12)   # let IAM changes propagate
    return role["Role"]["Arn"]


def find_kb(name: str):
    token = None
    while True:
        kwargs = {"nextToken": token} if token else {}
        page = agent.list_knowledge_bases(**kwargs)
        for kb in page.get("knowledgeBaseSummaries", []):
            if kb["name"] == name:
                return kb["knowledgeBaseId"]
        token = page.get("nextToken")
        if not token:
            return None


def wait_kb_active(kb_id: str) -> None:
    for _ in range(60):
        status = agent.get_knowledge_base(knowledgeBaseId=kb_id)["knowledgeBase"]["status"]
        if status == "ACTIVE":
            return
        if status in ("FAILED", "DELETE_UNSUCCESSFUL"):
            raise RuntimeError(f"KB {kb_id} status {status}")
        time.sleep(5)
    raise TimeoutError(f"KB {kb_id} not ACTIVE in time")


def create_kb(name: str, index: str, role_arn: str) -> str:
    existing = find_kb(name)
    if existing:
        print(f"  KB {name} already exists: {existing}")
        return existing
    index_arn = (f"arn:aws:s3vectors:{REGION}:{ACCOUNT}:"
                 f"bucket/{VECTOR_BUCKET}/index/{index}")
    resp = agent.create_knowledge_base(
        name=name,
        description=f"NovaMart policy knowledge base ({index})",
        roleArn=role_arn,
        knowledgeBaseConfiguration={
            "type": "VECTOR",
            "vectorKnowledgeBaseConfiguration": {
                "embeddingModelArn": EMBED_MODEL_ARN,
                "embeddingModelConfiguration": {
                    "bedrockEmbeddingModelConfiguration": {
                        "dimensions": 1024,
                        "embeddingDataType": "FLOAT32",
                    }
                },
            },
        },
        storageConfiguration={
            "type": "S3_VECTORS",
            "s3VectorsConfiguration": {"indexArn": index_arn},
        },
    )
    kb_id = resp["knowledgeBase"]["knowledgeBaseId"]
    wait_kb_active(kb_id)
    print(f"  Created KB {name}: {kb_id}")
    return kb_id


def ensure_data_source(kb_id: str, prefix: str) -> str:
    for ds in agent.list_data_sources(knowledgeBaseId=kb_id).get("dataSourceSummaries", []):
        return ds["dataSourceId"]
    resp = agent.create_data_source(
        knowledgeBaseId=kb_id,
        name=f"policy-docs-{prefix.strip('/').split('/')[-1]}",
        dataSourceConfiguration={
            "type": "S3",
            "s3Configuration": {
                "bucketArn": f"arn:aws:s3:::{POLICY_BUCKET}",
                "inclusionPrefixes": [prefix],
            },
        },
    )
    return resp["dataSource"]["dataSourceId"]


def sync(kb_id: str, ds_id: str) -> str:
    job = agent.start_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=ds_id)
    job_id = job["ingestionJob"]["ingestionJobId"]
    for _ in range(60):
        info = agent.get_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=ds_id,
                                       ingestionJobId=job_id)["ingestionJob"]
        if info["status"] in ("COMPLETE", "FAILED", "STOPPED"):
            if info["status"] != "COMPLETE":
                print("  Sync problem:", info.get("failureReasons"))
            return info["status"]
        time.sleep(5)
    return "TIMEOUT"


def main() -> None:
    print(f"Region {REGION} | account {ACCOUNT}")
    print(f"Policy bucket: {POLICY_BUCKET}\nVector bucket: {VECTOR_BUCKET}\n")
    role_arn = ensure_role()
    ids = {}
    for label, name, prefix, index in KBS:
        print(f"[{label}]")
        kb_id = create_kb(name, index, role_arn)
        ds_id = ensure_data_source(kb_id, prefix)
        print(f"  Sync: {sync(kb_id, ds_id)}")
        ids[label] = kb_id

    print("\nAdd these lines to your .env file:")
    print(f"RETURNS_KB_ID={ids['Returns']}")
    print(f"SHIPPING_KB_ID={ids['Shipping']}")
    print(f"WARRANTY_KB_ID={ids['Warranty']}")


if __name__ == "__main__":
    main()