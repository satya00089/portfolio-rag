"""Validate security-sensitive SAM template invariants without AWS access."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "template.json"


def load_template(path: Path = TEMPLATE_PATH) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Template root must be an object")
    return value


def validate_template(template: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    resources = template.get("Resources", {})
    function = resources.get("AssistantFunction", {})
    fp = function.get("Properties", {})
    api = resources.get("AssistantApi", {}).get("Properties", {})
    if template.get("Transform") != "AWS::Serverless-2016-10-31": errors.append("SAM transform is required")
    if (fp.get("Runtime"), fp.get("Handler")) != ("python3.12", "api.handler.handler"): errors.append("Lambda runtime or handler is incorrect")
    if "ReservedConcurrentExecutions" in fp: errors.append("reserved concurrency must remain unset to preserve account unreserved capacity")
    if fp.get("Timeout") != 30: errors.append("Lambda timeout must remain 30 seconds")
    if any(resource.get("Type") == "AWS::DynamoDB::Table" for resource in resources.values()): errors.append("runtime quota must not provision a DynamoDB table")
    cors = api.get("CorsConfiguration", {})
    if cors.get("AllowOrigins") != [{"Ref":"CorsOrigin"}] or "*" in cors.get("AllowOrigins", []): errors.append("CORS must use one exact configured origin")
    if set(cors.get("AllowMethods", [])) != {"GET","POST","OPTIONS"}: errors.append("unexpected CORS methods")
    settings = api.get("DefaultRouteSettings", {})
    if settings.get("ThrottlingRateLimit") != 1 or settings.get("ThrottlingBurstLimit") != 2: errors.append("API throttles must remain at 1 request/second with burst 2")
    routes = {event.get("Properties", {}).get("Path"): event.get("Properties", {}).get("Method") for event in fp.get("Events", {}).values()}
    if routes != {"/api/query":"POST","/api/health":"GET"}: errors.append("only the query and health routes are expected")
    guardrail = resources.get("BedrockGuardrail", {}).get("Properties", {})
    filters = guardrail.get("ContentPolicyConfig", {}).get("FiltersConfig", [])
    prompt_filter = next((item for item in filters if item.get("Type") == "PROMPT_ATTACK"), {})
    if not (prompt_filter.get("InputStrength") == "HIGH" and prompt_filter.get("InputAction") == "BLOCK" and prompt_filter.get("InputEnabled") is True): errors.append("high-strength input prompt attack filter is required")
    if not (prompt_filter.get("OutputStrength") == "NONE" and prompt_filter.get("OutputAction") == "NONE" and prompt_filter.get("OutputEnabled") is False): errors.append("prompt attack output filtering must be disabled")
    pii_items = guardrail.get("SensitiveInformationPolicyConfig", {}).get("PiiEntitiesConfig", [])
    pii = {item.get("Type") for item in pii_items}
    if not {"EMAIL","PHONE","ADDRESS"}.issubset(pii) or "NAME" in pii or any(item.get("Action") != "BLOCK" or item.get("InputAction") != "BLOCK" or item.get("OutputAction") != "BLOCK" for item in pii_items): errors.append("contact PII filters must block input/output without blocking public names")
    version = resources.get("BedrockGuardrailVersion", {})
    if version.get("Type") != "AWS::Bedrock::GuardrailVersion" or version.get("Properties", {}).get("GuardrailIdentifier") != {"Fn::GetAtt":["BedrockGuardrail","GuardrailId"]}: errors.append("a numeric immutable version must reference the configured guardrail ID")
    bucket_parameter = template.get("Parameters", {}).get("RuntimeQuotaBucketName", {})
    if (bucket_parameter.get("Type"), bucket_parameter.get("MinLength"), bucket_parameter.get("MaxLength")) != ("String", 3, 63): errors.append("runtime quota bucket must be an explicit existing bucket parameter")
    environment = fp.get("Environment", {}).get("Variables", {})
    if environment.get("RATE_LIMIT_MODE") != "s3" or environment.get("RATE_LIMIT_BUCKET") != {"Ref":"RuntimeQuotaBucketName"} or environment.get("RATE_LIMIT_EXPECTED_BUCKET_OWNER") != {"Ref":"AWS::AccountId"}: errors.append("runtime quota must use the explicit S3 bucket and expected account owner")
    if "RATE_LIMIT_TABLE" in environment or "DAILY_REQUEST_LIMIT" in environment: errors.append("DynamoDB quota configuration must be absent")
    if environment.get("BEDROCK_GUARDRAIL_ID") != {"Fn::GetAtt":["BedrockGuardrailVersion","GuardrailId"]} or environment.get("BEDROCK_GUARDRAIL_VERSION") != {"Fn::GetAtt":["BedrockGuardrailVersion","Version"]}: errors.append("Lambda guardrail ID/version must come from the immutable version resource")
    role_statements = resources.get("AssistantExecutionRole", {}).get("Properties", {}).get("Policies", [{}])[0].get("PolicyDocument", {}).get("Statement", [])
    if any(s.get("Action") in ("*", ["*"]) or s.get("Resource") == "*" for s in role_statements): errors.append("wildcard IAM permission is forbidden")
    all_actions = {a for statement in role_statements for a in ([statement["Action"]] if isinstance(statement.get("Action"), str) else statement.get("Action", [])) if isinstance(a, str)}
    expected_actions = {"logs:CreateLogStream","logs:PutLogEvents","s3:PutObject","s3vectors:GetIndex","s3vectors:QueryVectors","bedrock:InvokeModel","bedrock:ApplyGuardrail"}
    if all_actions != expected_actions: errors.append("execution role actions must match the scoped runtime allowlist")
    vector_actions = {a for a in all_actions if a.startswith("s3vectors:")}
    if vector_actions != {"s3vectors:GetIndex","s3vectors:QueryVectors"}: errors.append("vector role must be read-only and limited to GetIndex/QueryVectors")
    vector_statement = next((s for s in role_statements if "s3vectors:QueryVectors" in (s["Action"] if isinstance(s.get("Action"), list) else [s.get("Action")])), {})
    expected_vector_arn = {"Fn::Sub":"arn:${AWS::Partition}:s3vectors:${AWS::Region}:${AWS::AccountId}:bucket/portfolio-field-notes/index/portfolio-titan-v2"}
    if vector_statement.get("Resource") != expected_vector_arn: errors.append("vector permission must target only the existing portfolio index")
    model_statements = [s for s in role_statements if "bedrock:InvokeModel" in ([s["Action"]] if isinstance(s.get("Action"), str) else s.get("Action", []))]
    titan = [s for s in model_statements if "amazon.titan-embed-text-v2:0" in json.dumps(s.get("Resource"))]
    chat = [s for s in model_statements if "openai.gpt-oss-20b-1:0" in json.dumps(s.get("Resource"))]
    if len(titan) != 1 or "Condition" in titan[0]: errors.append("Titan must have exactly one unconditioned embedding permission")
    if len(chat) != 2 or not any(s.get("Effect") == "Deny" and "StringNotEquals" in json.dumps(s.get("Condition")) for s in chat) or not any(s.get("Effect") == "Allow" and "StringEquals" in json.dumps(s.get("Condition")) for s in chat): errors.append("GPT-OSS must require the exact pinned guardrail identifier")
    if not any(s.get("Action") == "bedrock:ApplyGuardrail" and s.get("Resource") == {"Fn::GetAtt":["BedrockGuardrail","GuardrailArn"]} for s in role_statements): errors.append("guardrail apply permission must target the exact configured guardrail")
    quota_statement = next((s for s in role_statements if s.get("Action") == "s3:PutObject"), {})
    expected_quota_arn = {"Fn::Sub":"arn:${AWS::Partition}:s3:::${RuntimeQuotaBucketName}/portfolio/runtime-quota/v1/*"}
    expected_conditions = {"StringEquals":{"s3:if-none-match":"*","s3:x-amz-server-side-encryption":"AES256"}}
    if quota_statement.get("Resource") != expected_quota_arn or quota_statement.get("Condition") != expected_conditions: errors.append("quota PutObject must require If-None-Match and AES256 on the dedicated runtime prefix")
    s3_actions = {action for statement in role_statements for action in ([statement.get("Action")] if isinstance(statement.get("Action"), str) else statement.get("Action", [])) if isinstance(action, str) and action.startswith("s3:")}
    if s3_actions != {"s3:PutObject"}: errors.append("runtime S3 permission must be PutObject only")
    if "AWS_BEARER_TOKEN_BEDROCK" in json.dumps(template): errors.append("bearer credential environment variables are forbidden")
    return errors


if __name__ == "__main__":
    errors = validate_template(load_template())
    if errors:
        raise SystemExit("Invalid deployment package: " + "; ".join(errors))
    print("Template invariants passed; no AWS calls were made.")
