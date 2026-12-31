from __future__ import annotations

import copy
import importlib
import json
import sys
import tempfile
import types
from pathlib import Path

from deploy.package_lambda import ROOT, build_package
from deploy.check_artifact_bucket import verify_bucket
from deploy.validate_template import load_template, validate_template


def test_sam_template_has_scoped_runtime_and_guardrail_controls():
    template = load_template()
    assert validate_template(template) == []
    resources = template["Resources"]
    statements = resources["AssistantExecutionRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    actions = {action for statement in statements for action in ([statement["Action"]] if isinstance(statement.get("Action"), str) else statement.get("Action", []))}
    assert "s3vectors:QueryVectors" in actions
    assert "s3vectors:PutVectors" not in actions
    assert "s3vectors:DeleteVectors" not in actions
    assert "iam:*" not in actions
    assert resources["BedrockGuardrailVersion"]["Type"] == "AWS::Bedrock::GuardrailVersion"
    assert not any(resource.get("Type") == "AWS::S3::Bucket" for resource in resources.values())
    assert resources["AssistantFunction"]["Properties"]["Environment"]["Variables"]["BEDROCK_GUARDRAIL_REQUIRED"] == "true"
    assert "DailyRequestLimit" not in template["Parameters"]
    assert "DailyQuotaTable" not in resources
    function_properties = resources["AssistantFunction"]["Properties"]
    assert "ReservedConcurrentExecutions" not in function_properties
    route_settings = resources["AssistantApi"]["Properties"]["DefaultRouteSettings"]
    assert route_settings["ThrottlingRateLimit"] == 1
    assert route_settings["ThrottlingBurstLimit"] == 2
    variables = function_properties["Environment"]["Variables"]
    assert variables["RATE_LIMIT_MODE"] == "s3"
    assert variables["RATE_LIMIT_BUCKET"] == {"Ref": "RuntimeQuotaBucketName"}
    assert variables["RATE_LIMIT_EXPECTED_BUCKET_OWNER"] == {"Ref": "AWS::AccountId"}
    quota_policy = next(statement for statement in statements if statement.get("Action") == "s3:PutObject")
    assert quota_policy["Resource"] == {"Fn::Sub": "arn:${AWS::Partition}:s3:::${RuntimeQuotaBucketName}/portfolio/runtime-quota/v1/*"}
    assert quota_policy["Condition"] == {"StringEquals": {"s3:if-none-match": "*", "s3:x-amz-server-side-encryption": "AES256"}}
    assert not any("dynamodb:" in json.dumps(statement) for statement in statements)
    assert not any(statement.get("Action") in ("s3:GetObject", "s3:ListBucket", "s3:DeleteObject") for statement in statements)
    prompt_attack = next(item for item in resources["BedrockGuardrail"]["Properties"]["ContentPolicyConfig"]["FiltersConfig"] if item["Type"] == "PROMPT_ATTACK")
    assert prompt_attack["InputStrength"] == "HIGH" and prompt_attack["InputAction"] == "BLOCK" and prompt_attack["InputEnabled"] is True
    assert prompt_attack["OutputStrength"] == "NONE" and prompt_attack["OutputAction"] == "NONE" and prompt_attack["OutputEnabled"] is False
    version_ref = resources["BedrockGuardrailVersion"]["Properties"]["GuardrailIdentifier"]
    assert version_ref == {"Fn::GetAtt":["BedrockGuardrail","GuardrailId"]}
    assert resources["BedrockGuardrailVersion"]["Type"] == "AWS::Bedrock::GuardrailVersion"
    assert not any(resource.get("Type") == "AWS::S3::Bucket" for resource in resources.values())
    assert variables["BEDROCK_GUARDRAIL_ID"] == {"Fn::GetAtt":["BedrockGuardrailVersion","GuardrailId"]}
    assert variables["BEDROCK_GUARDRAIL_VERSION"] == {"Fn::GetAtt":["BedrockGuardrailVersion","Version"]}
    content_filters = resources["BedrockGuardrail"]["Properties"]["ContentPolicyConfig"]["FiltersConfig"]
    assert all(item["InputAction"] == "BLOCK" for item in content_filters)
    assert all(item["OutputAction"] == "BLOCK" for item in content_filters if item["Type"] != "PROMPT_ATTACK")
    pii = resources["BedrockGuardrail"]["Properties"]["SensitiveInformationPolicyConfig"]["PiiEntitiesConfig"]
    assert all(item["InputAction"] == "BLOCK" and item["OutputAction"] == "BLOCK" for item in pii)
    assert "NAME" not in {item["Type"] for item in pii}


def test_sam_config_requires_existing_bucket_and_never_resolves_or_creates_one():
    config = (ROOT / "samconfig.example.toml").read_text(encoding="utf-8")
    assert 's3_bucket = "nextgen-deployment-artifacts-402116777353-ap-south-1"' in config
    assert 'stack_name = "portfolio-field-notes"' in config
    assert 's3_prefix = "portfolio"' in config
    assert "DailyRequestLimit" not in config
    assert "RuntimeQuotaBucketName=nextgen-deployment-artifacts-402116777353-ap-south-1" in config
    assert "resolve_s3" not in config


def test_artifact_bucket_checker_reads_only_named_bucket_security_metadata():
    class FakeS3:
        def __init__(self):
            self.calls = []

        def get_bucket_location(self, **kwargs):
            self.calls.append(("location", kwargs))
            return {"LocationConstraint": "ap-south-1"}

        def get_bucket_encryption(self, **kwargs):
            self.calls.append(("encryption", kwargs))
            return {"ServerSideEncryptionConfiguration": {"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}}

        def get_public_access_block(self, **kwargs):
            self.calls.append(("public_access", kwargs))
            return {"PublicAccessBlockConfiguration": {key: True for key in ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")}}

        def get_bucket_policy_status(self, **kwargs):
            self.calls.append(("policy_status", kwargs))
            return {"PolicyStatus": {"IsPublic": False}}

    client = FakeS3()
    result = verify_bucket(client, "portfolio-artifacts-ap-south-1")
    assert result["region"] == "ap-south-1" and result["default_encryption"] == ["AES256"]
    assert result["all_public_access_blocks"] is True and result["bucket_policy_public"] is False
    assert result["objects_listed"] is False
    assert [name for name, _ in client.calls] == ["location", "encryption", "public_access", "policy_status"]
    assert all(args == {"Bucket": "portfolio-artifacts-ap-south-1"} for _, args in client.calls)


def test_artifact_bucket_checker_rejects_region_and_public_controls():
    class FakeS3:
        region = "us-east-1"
        is_public = False
        block_all = True

        def get_bucket_location(self, **kwargs):
            return {"LocationConstraint": self.region}

        def get_bucket_encryption(self, **kwargs):
            return {"ServerSideEncryptionConfiguration": {"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}}

        def get_public_access_block(self, **kwargs):
            flags = ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")
            return {"PublicAccessBlockConfiguration": {key: self.block_all for key in flags}}

        def get_bucket_policy_status(self, **kwargs):
            return {"PolicyStatus": {"IsPublic": self.is_public}}

    import pytest

    client = FakeS3()
    with pytest.raises(ValueError, match="ap-south-1"):
        verify_bucket(client, "portfolio-artifacts-ap-south-1")
    client.region = "ap-south-1"
    client.block_all = False
    with pytest.raises(ValueError, match="public-access blocks"):
        verify_bucket(client, "portfolio-artifacts-ap-south-1")
    client.block_all = True
    client.is_public = True
    with pytest.raises(ValueError, match="non-public"):
        verify_bucket(client, "portfolio-artifacts-ap-south-1")


def test_template_validator_rejects_wildcard_cors_and_unguarded_chat():
    template = load_template()
    broken = copy.deepcopy(template)
    broken["Resources"]["AssistantApi"]["Properties"]["CorsConfiguration"]["AllowOrigins"] = ["*"]
    broken["Resources"]["AssistantFunction"]["Properties"]["ReservedConcurrentExecutions"] = 200
    errors = validate_template(broken)
    assert any("CORS" in error for error in errors)
    assert any("reserved concurrency" in error for error in errors)

    broken = copy.deepcopy(template)
    role_statements = broken["Resources"]["AssistantExecutionRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    role_statements[:] = [statement for statement in role_statements if "openai.gpt-oss-20b-1:0" not in json.dumps(statement)]
    errors = validate_template(broken)
    assert any("GPT-OSS" in error for error in errors)


def test_lambda_package_is_deterministic_minimal_and_contains_no_dev_fixtures():
    build_root = ROOT / "deploy" / "build"
    build_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build_root) as temp:
        first = Path(temp) / "first"
        second = Path(temp) / "second"
        first_entries = build_package(first)
        second_entries = build_package(second)
        assert first_entries == second_entries
        first_manifest = json.loads((first / "package-manifest.json").read_text())
        second_manifest = json.loads((second / "package-manifest.json").read_text())
        assert first_manifest == second_manifest
        paths = set(first_manifest["files"])
        assert {"api/main.py", "api/titan.py", "api/handler.py", "api/public_resume.json", "content/published_notes.json", "scripts/index_notes.py", "requirements.txt"}.issubset(paths)
        assert not any("fixture" in path.lower() or "example" in path.lower() or path.startswith("tests/") for path in paths)
        assert "mangum==0.19.0" in (first / "requirements.txt").read_text()
        assert not any(path.endswith(".env") for path in paths)
        assert not any("__pycache__" in path.split("/") or path.endswith(".pyc") for path in paths)
        assert not any("__pycache__" in item.relative_to(first).parts or item.suffix == ".pyc" for item in first.rglob("*"))


def test_lambda_entrypoint_wraps_fastapi_with_mangum(monkeypatch):
    captured = {}

    class FakeMangum:
        def __init__(self, app, lifespan):
            captured["app"] = app
            captured["lifespan"] = lifespan

    fake = types.ModuleType("mangum")
    fake.Mangum = FakeMangum
    monkeypatch.setitem(sys.modules, "mangum", fake)
    sys.modules.pop("api.handler", None)
    handler = importlib.import_module("api.handler")
    from api.main import app
    assert captured == {"app": app, "lifespan": "off"}
    assert isinstance(handler.handler, FakeMangum)
