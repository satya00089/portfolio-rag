# Portfolio assistant SAM package

This package is a local, reviewable AWS SAM/CloudFormation candidate. It has not been deployed and the stack has not been applied.

## Build and validate locally

From the backend repository root:

```sh
python deploy/package_lambda.py
python deploy/validate_template.py
sam validate --template-file template.json
sam build --template-file template.json
```

`package_lambda.py` copies only the API modules, the public résumé projection, the published-note manifest, the note schema helper, and the pinned Lambda dependency lock into `deploy/build/lambda-src`. It prints a deterministic hash over sorted file hashes. `deploy/build/` is ignored by Git. SAM build installs the pinned dependencies in `requirements-lambda.txt`; no AWS access is required for the local build.

The first deploy is deliberately not automated here. After separately approving a stage name, CORS origin, artifact bucket policy, and deployment identity, review a change set before executing it. `samconfig.example.toml` shows the non-secret shape. Do not put credentials in SAM parameters or config.

## Stack controls

- Python 3.12 Lambda, Mangum adapter, 30 second timeout, 512 MiB, reserved concurrency 2, and 14 day CloudWatch log retention.
- API Gateway HTTP API exposes only `GET /api/health` and `POST /api/query`. One exact HTTPS CORS origin is configured. API throttling is 5 requests/second with a burst of 10.
- DynamoDB uses one `pk` string, on-demand billing, TTL on `expiresAt`, and retain-on-stack-delete. The application uses a conditional atomic UTC-day counter capped at 20 total requests per day. The execution role can only call `UpdateItem` on this table.
- The runtime role can query the existing `portfolio-field-notes/portfolio-titan-v2` index and read its contract, embed with Titan Text Embeddings V2, invoke GPT-OSS 20B, apply one exact Bedrock Guardrail, and write streams in its own log group. It has no vector write, index-management, IAM, or infrastructure permissions.
- The Guardrail resource enables high-strength prompt-attack filtering, medium content filters, and blocks email, phone, and physical-address PII on input and output. It does not filter `NAME`, so public résumé name facts remain answerable. CloudFormation creates an immutable numeric version. The function receives that version. IAM allows GPT-OSS only when `bedrock:GuardrailIdentifier` equals that exact ARN plus numeric version, and explicitly denies missing/mismatched identifiers. Titan has a separate unconditioned embedding permission and is not sent through the chat Guardrail.
- The app fails closed if the daily limiter or numeric Guardrail configuration is missing. It continues to keep public résumé answers direct and static Field Notes available without calling a model.

## Egress needed for a future SAM deploy

No AWS deployment requests were made from this environment. Its effective AWS allowlist currently contains only `bedrock-runtime.ap-south-1.amazonaws.com`, `s3vectors.ap-south-1.amazonaws.com`, `s3vectors.ap-south-1.api.aws`, and `sts.ap-south-1.amazonaws.com`.

For `sam deploy` with a packaged artifact, add these outbound hosts before deployment:

- `cloudformation.ap-south-1.amazonaws.com` for stack/change-set operations.
- `s3.ap-south-1.amazonaws.com` and the exact selected artifact bucket host `<bucket>.s3.ap-south-1.amazonaws.com` for artifact upload/download. If SAM creates a managed bucket, its generated bucket hostname must be added after it is known.
- `sts.ap-south-1.amazonaws.com` is already allowed for AWS CLI identity/role checks.

For a post-deploy HTTP smoke check from this environment, add the exact generated host `<api-id>.execute-api.ap-south-1.amazonaws.com` after the API exists. The API ID and artifact bucket do not exist in this package, so their hostnames cannot yet be supplied.

CloudFormation performs the resource operations service-side; this CLI flow does not need direct Lambda, DynamoDB, API Gateway, CloudWatch Logs, or Bedrock control-plane calls. A direct IAM policy simulation would require `iam.amazonaws.com`, which is not currently allowed. No role exists yet to simulate, so the execution-role permission availability could not be verified. No access keys, session tokens, or identity details were read or printed. This template has not been deployed and does not establish that the caller has permission to create its resources.

## Guardrail variable cost estimate

The current guardrail-marked input is bounded to 15,316 characters: the 816-character system instruction, up to 13,500 characters of evidence, and a 1,000-character question. Counting those input components separately at one text unit per 1,000 characters gives at most 16 input units. The accepted final output is bounded to 2,000 characters (2 output units), for 18 units per request. At AWS's published rates of $0.15 per 1,000 content-filter text units and $0.10 per 1,000 sensitive-information text units, this is at most **$0.0045 per request**, or **$2.70 for 600 requests/month** (20/day for 30 days). This is a conservative filter-only estimate; model inference, API Gateway, Lambda, DynamoDB, and log charges are separate. The latest bounded live GPT-OSS check used 364 input and 239 output model tokens, but its token totals do not replace the character-based guardrail ceiling. No live Guardrail inference was run for this package.

AWS pricing source: <https://aws.amazon.com/bedrock/pricing/> (Guardrails: $0.15/1,000 text units for content filters, $0.10/1,000 for sensitive information; a text unit is up to 1,000 characters). Pricing can change; re-check before any deployment.

## AWS references

- Guardrail resources: <https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-bedrock-guardrail.html>
- Immutable numeric versions: <https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-bedrock-guardrailversion.html>
- IAM guardrail enforcement: <https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-permissions-id.html>
- SAM HTTP API: <https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/sam-resource-httpapi.html>
- GPT-OSS 20B Guardrails support: <https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html>
- Bedrock Guardrails pricing: <https://aws.amazon.com/bedrock/pricing/>
