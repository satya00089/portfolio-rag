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
    table = resources.get("DailyQuotaTable", {}).get("Properties", {})
    if template.get("Transform") != "AWS::Serverless-2016-10-31": errors.append("SAM transform is required")
    if (fp.get("Runtime"), fp.get("Handler")) != ("python3.12", "api.handler.handler"): errors.append("Lambda runtime or handler is incorrect")
    if fp.get("ReservedConcurrentExecutions") != 2: errors.append("reserved concurrency must remain capped at 2")
    if fp.get("Timeout") != 30: errors.append("Lambda timeout must remain 30 seconds")
    if table.get("BillingMode") != "PAY_PER_REQUEST": errors.append("quota table must be on-demand")
    if table.get("TimeToLiveSpecification") != {"AttributeName":"expiresAt","Enabled":True}: errors.append("quota TTL must be enabled on expiresAt")
    if table.get("KeySchema") != [{"AttributeName":"pk","KeyType":"HASH"}]: errors.append("quota table must use the single pk partition key")
    cors = api.get("CorsConfiguration", {})
    if cors.get("AllowOrigins") != [{"Ref":"CorsOrigin"}] or "*" in cors.get("AllowOrigins", []): errors.append("CORS must use one exact configured origin")
    if set(cors.get("AllowMethods", [])) != {"GET","POST","OPTIONS"}: errors.append("unexpected CORS methods")
    settings = api.get("DefaultRouteSettings", {})
    if settings.get("ThrottlingRateLimit") != 5 or settings.get("ThrottlingBurstLimit") != 10: errors.append("API throttles must be explicitly bounded")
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
    daily = template.get("Parameters", {}).get("DailyRequestLimit", {})
    if (daily.get("Type"), daily.get("Default"), daily.get("MinValue"), daily.get("MaxValue")) != ("Number", 5, 1, 20): errors.append("daily request limit must default to 5 and remain within 1..20")
    if fp.get("Environment", {}).get("Variables", {}).get("DAILY_REQUEST_LIMIT") != {"Ref":"DailyRequestLimit"}: errors.append("daily request limit parameter must reach the Lambda")
    environment = fp.get("Environment", {}).get("Variables", {})
    if environment.get("BEDROCK_GUARDRAIL_ID") != {"Fn::GetAtt":["BedrockGuardrailVersion","GuardrailId"]} or environment.get("BEDROCK_GUARDRAIL_VERSION") != {"Fn::GetAtt":["BedrockGuardrailVersion","Version"]}: errors.append("Lambda guardrail ID/version must come from the immutable version resource")
    role_statements = resources.get("AssistantExecutionRole", {}).get("Properties", {}).get("Policies", [{}])[0].get("PolicyDocument", {}).get("Statement", [])
    if any(s.get("Action") in ("*", ["*"]) or s.get("Resource") == "*" for s in role_statements): errors.append("wildcard IAM permission is forbidden")
    all_actions = {a for statement in role_statements for a in ([statement["Action"]] if isinstance(statement.get("Action"), str) else statement.get("Action", [])) if isinstance(a, str)}
    expected_actions = {"logs:CreateLogStream","logs:PutLogEvents","dynamodb:UpdateItem","s3vectors:GetIndex","s3vectors:QueryVectors","bedrock:InvokeModel","bedrock:ApplyGuardrail"}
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
    if not any(s.get("Action") == "dynamodb:UpdateItem" and s.get("Resource") == {"Fn::GetAtt":["DailyQuotaTable","Arn"]} for s in role_statements): errors.append("only the quota table UpdateItem permission is expected")
    if "AWS_BEARER_TOKEN_BEDROCK" in json.dumps(template): errors.append("bearer credential environment variables are forbidden")
    return errors


def validate_artifact_controls(bucket_template_path: Path = ROOT / "deploy" / "artifact-bucket.template.json", policy_path: Path = ROOT / "deploy" / "artifact-uploader-policy.json") -> list[str]:
    errors: list[str] = []
    bucket_template = json.loads(Path(bucket_template_path).read_text(encoding="utf-8"))
    resources = bucket_template.get("Resources", {})
    bucket = resources.get("DeploymentArtifactBucket", {})
    properties = bucket.get("Properties", {})
    expected_name = "portfolio-field-notes-deploy-402116777353-ap-south-1"
    if bucket.get("Type") != "AWS::S3::Bucket" or properties.get("BucketName") != expected_name: errors.append("artifact bucket must use the dedicated deterministic name")
    if properties.get("BucketEncryption", {}).get("ServerSideEncryptionConfiguration", [{}])[0].get("ServerSideEncryptionByDefault", {}).get("SSEAlgorithm") != "AES256": errors.append("artifact bucket must use SSE-S3 encryption")
    expected_block = {"BlockPublicAcls":True,"IgnorePublicAcls":True,"BlockPublicPolicy":True,"RestrictPublicBuckets":True}
    if properties.get("PublicAccessBlockConfiguration") != expected_block: errors.append("artifact bucket must block all public access")
    lifecycle = properties.get("LifecycleConfiguration", {}).get("Rules", [])
    if not any(rule.get("Prefix") == "sam-artifacts/" and rule.get("ExpirationInDays") == 30 and rule.get("AbortIncompleteMultipartUpload", {}).get("DaysAfterInitiation") == 7 for rule in lifecycle): errors.append("artifact lifecycle and multipart cleanup are required")
    if bucket.get("DeletionPolicy") != "Retain": errors.append("artifact bucket must be retained on stack deletion")
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    statements = policy.get("Statement", [])
    bucket_arn = "arn:aws:s3:::" + expected_name
    object_arn = bucket_arn + "/sam-artifacts/*"
    if any(statement.get("Resource") == "*" for statement in statements): errors.append("artifact uploader policy must not use wildcard resources")
    if not any(statement.get("Resource") == bucket_arn and set(statement.get("Action", [])) == {"s3:GetBucketLocation","s3:ListBucket"} for statement in statements): errors.append("artifact bucket discovery must be limited to the dedicated bucket")
    if not any(statement.get("Resource") == object_arn and set(statement.get("Action", [])) == {"s3:PutObject","s3:GetObject","s3:AbortMultipartUpload"} for statement in statements): errors.append("artifact object access must be limited to the SAM prefix")
    return errors


if __name__ == "__main__":
    errors = validate_template(load_template()) + validate_artifact_controls()
    if errors:
        raise SystemExit("Invalid deployment package: " + "; ".join(errors))
    print("Template invariants passed; no AWS calls were made.")
