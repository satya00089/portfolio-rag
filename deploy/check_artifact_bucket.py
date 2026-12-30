"""Read-only checks for a specifically named existing SAM artifact bucket."""
from __future__ import annotations

import argparse
import json
import re
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

REGION = "ap-south-1"
BUCKET_PATTERN = re.compile(r"^(?=.{3,63}$)(?!.*\.\.)[a-z0-9][a-z0-9.-]*[a-z0-9]$")


def verify_bucket(client: Any, bucket: str) -> dict[str, Any]:
    """Read only metadata for one named bucket. Never lists buckets or objects."""
    if not isinstance(bucket, str) or not BUCKET_PATTERN.fullmatch(bucket) or re.fullmatch(r"\d+\.\d+\.\d+\.\d+", bucket):
        raise ValueError("Supply one valid existing S3 bucket name")
    location_value = client.get_bucket_location(Bucket=bucket).get("LocationConstraint")
    actual_region = location_value or "us-east-1"
    if actual_region != REGION:
        raise ValueError("Artifact bucket must be in ap-south-1")

    encryption = client.get_bucket_encryption(Bucket=bucket).get("ServerSideEncryptionConfiguration", {})
    algorithms = {
        rule.get("ApplyServerSideEncryptionByDefault", {}).get("SSEAlgorithm")
        for rule in encryption.get("Rules", [])
        if isinstance(rule, dict)
    }
    algorithms.discard(None)
    if not algorithms or not algorithms.issubset({"AES256", "aws:kms", "aws:kms:dsse"}):
        raise ValueError("Artifact bucket must have supported default server-side encryption")

    block = client.get_public_access_block(Bucket=bucket).get("PublicAccessBlockConfiguration", {})
    required_flags = ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")
    if not all(block.get(flag) is True for flag in required_flags):
        raise ValueError("Artifact bucket must enable all four public-access blocks")

    is_public = client.get_bucket_policy_status(Bucket=bucket).get("PolicyStatus", {}).get("IsPublic")
    if is_public is not False:
        raise ValueError("Artifact bucket policy must be non-public")
    return {
        "bucket": bucket,
        "region": actual_region,
        "default_encryption": sorted(algorithms),
        "all_public_access_blocks": True,
        "bucket_policy_public": False,
        "objects_listed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bucket", help="one existing private general-purpose artifact bucket")
    args = parser.parse_args()
    client = boto3.client(
        "s3",
        region_name=REGION,
        endpoint_url=f"https://s3.{REGION}.amazonaws.com",
        config=Config(connect_timeout=3, read_timeout=5, retries={"max_attempts": 0}),
    )
    try:
        print(json.dumps(verify_bucket(client, args.bucket), sort_keys=True))
        return 0
    except (ValueError, ClientError, BotoCoreError) as exc:
        code = exc.response.get("Error", {}).get("Code", type(exc).__name__) if isinstance(exc, ClientError) else type(exc).__name__
        print(json.dumps({"status": "blocked", "reason": code}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
