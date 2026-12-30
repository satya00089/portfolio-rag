from __future__ import annotations

import copy
import importlib
import json
import sys
import tempfile
import types
from pathlib import Path

from deploy.package_lambda import ROOT, build_package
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
    assert resources["AssistantFunction"]["Properties"]["Environment"]["Variables"]["BEDROCK_GUARDRAIL_REQUIRED"] == "true"
    content_filters = resources["BedrockGuardrail"]["Properties"]["ContentPolicyConfig"]["FiltersConfig"]
    assert all(item["InputAction"] == "BLOCK" and item["OutputAction"] == "BLOCK" for item in content_filters)
    pii = resources["BedrockGuardrail"]["Properties"]["SensitiveInformationPolicyConfig"]["PiiEntitiesConfig"]
    assert all(item["InputAction"] == "BLOCK" and item["OutputAction"] == "BLOCK" for item in pii)
    assert "NAME" not in {item["Type"] for item in pii}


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
