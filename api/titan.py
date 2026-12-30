"""Small SigV4 Bedrock client shared by indexing and query code."""
import json
import math
import os
from typing import Any

import boto3
from botocore.config import Config

MODEL = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 1024
_client: Any = None


def _bedrock_client():
    global _client
    if _client is None:
        region = os.getenv("BEDROCK_REGION", "ap-south-1")
        if not region or not all(c.isalnum() or c == "-" for c in region):
            raise ValueError("Invalid BEDROCK_REGION")
        # Standard AWS credential chain; never consume the Bedrock bearer token.
        _client = boto3.Session().client(
            "bedrock-runtime",
            region_name=region,
            config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 0}),
        )
    return _client


def embed(text: str) -> list[float]:
    """Create a normalized Titan vector using AWS SDK SigV4 authentication."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot embed empty text")
    response = _bedrock_client().invoke_model(
        modelId=MODEL,
        body=json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
        contentType="application/json",
        accept="application/json",
    )
    try:
        vector = json.loads(response["body"].read()).get("embedding")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise RuntimeError("Bedrock returned an invalid Titan embedding") from None
    if (
        not isinstance(vector, list)
        or len(vector) != DIMENSIONS
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in vector)
        or not any(vector)
    ):
        raise RuntimeError("Bedrock returned an invalid Titan embedding")
    return vector
