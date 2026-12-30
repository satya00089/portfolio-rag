# Portfolio assistant SAM package

This package is a local, reviewable AWS SAM/CloudFormation candidate. It has not been deployed and the stack has not been applied.

## Build and validate locally

From the backend repository root:

```sh
python deploy/package_lambda.py
python deploy/validate_template.py
cfn-lint -t template.json deploy/artifact-bucket.template.json
sam validate --template-file template.json --region ap-south-1 --lint
sam build --template-file template.json
```

`package_lambda.py` copies only the API modules, the public résumé projection, the published-note manifest, the note schema helper, and the pinned Lambda dependency lock into `deploy/build/lambda-src`. It prints a deterministic hash over sorted file hashes. `deploy/build/` and `.aws-sam/` are ignored by Git. The package builder removes any `__pycache__` and `.pyc` files before writing its manifest. SAM build installs the pinned dependencies in `requirements-lambda.txt`; no AWS access is required for the local build.

The first deploy is deliberately not automated here. `deploy/artifact-bucket.template.json` describes the deterministic `portfolio-field-notes-deploy-402116777353-ap-south-1` bucket with SSE-S3 encryption, bucket-owner-enforced ownership, all public-access blocks, a 30-day artifact lifecycle, and seven-day incomplete-multipart cleanup. `deploy/artifact-uploader-policy.json` is an identity policy for a separate deployment principal; it scopes bucket discovery to that bucket and object operations to the `sam-artifacts/*` prefix. Do not attach it to the Lambda runtime role. The bucket does not exist because this template has not been applied. Review the deployment identity and both stack change sets before executing either. `samconfig.example.toml` uses this fixed bucket and does not use `--resolve-s3`. Do not put credentials in SAM parameters or config.

## Stack controls

- Python 3.12 Lambda, Mangum adapter, 30 second timeout, 512 MiB, reserved concurrency 2, and 14 day CloudWatch log retention.
- API Gateway HTTP API exposes only `GET /api/health` and `POST /api/query`. One exact HTTPS CORS origin is configured. API throttling is 5 requests/second with a burst of 10.
- DynamoDB uses one `pk` string, on-demand billing, TTL on `expiresAt`, and retain-on-stack-delete. `DailyRequestLimit` is a validated stack parameter from 1 through 20, defaults to 5, and drives the conditional atomic UTC-day counter. The 20-request ceiling is available only by explicitly selecting 20. The execution role can only call `UpdateItem` on this table.
- The runtime role can query the existing `portfolio-field-notes/portfolio-titan-v2` index and read its contract, embed with Titan Text Embeddings V2, invoke GPT-OSS 20B, apply one exact Bedrock Guardrail, and write streams in its own log group. It has no vector write, index-management, IAM, or infrastructure permissions.
- The Guardrail resource enables high-strength input prompt-attack filtering, medium content filters, and blocks email, phone, and physical-address PII on input and output. Prompt-attack output evaluation is explicitly disabled with `OutputStrength: NONE`, `OutputEnabled: false`, and `OutputAction: NONE`, matching the service's input-only prompt-attack policy. It does not filter `NAME`, so public résumé name facts remain answerable. CloudFormation creates an immutable numeric version; `GetAtt` values for its `GuardrailId` and `Version` populate the function environment. IAM allows GPT-OSS only when `bedrock:GuardrailIdentifier` equals that exact ARN plus numeric version, and explicitly denies missing/mismatched identifiers. Titan has a separate unconditioned embedding permission and is not sent through the chat Guardrail.
- With a native Guardrail configured, the trusted system instruction stays plain text. Only the bounded evidence and question are separately labeled user-side `guardContent` blocks, with `grounding_source` and `query` qualifiers. Every untrusted evidence and query character is in those guarded blocks.
- The app fails closed if the daily limiter or numeric Guardrail configuration is missing. It continues to keep public résumé answers direct and static Field Notes available without calling a model.

## Egress needed for a future SAM deploy

No AWS deployment requests were made from this environment. Its effective AWS allowlist currently contains only `bedrock-runtime.ap-south-1.amazonaws.com`, `s3vectors.ap-south-1.amazonaws.com`, `s3vectors.ap-south-1.api.aws`, and `sts.ap-south-1.amazonaws.com`.

For `sam deploy` with the prepared artifact bucket, add these outbound hosts before deployment:

- `cloudformation.ap-south-1.amazonaws.com` for stack/change-set operations.
- `s3.ap-south-1.amazonaws.com` and `portfolio-field-notes-deploy-402116777353-ap-south-1.s3.ap-south-1.amazonaws.com` for artifact upload/download.
- `sts.ap-south-1.amazonaws.com` is already allowed for AWS CLI identity/role checks.
- `pypi.org` and `files.pythonhosted.org` are already present in the environment's effective package-manager allowlist for the local SAM build.

For a post-deploy HTTP smoke check from this environment, add the exact generated host `<api-id>.execute-api.ap-south-1.amazonaws.com` after the API exists. A direct IAM policy simulation would require `iam.amazonaws.com`, which is not currently allowed; no role exists yet to simulate, so execution-role permission availability could not be verified. CloudFormation performs resource operations service-side; the deployment CLI does not need direct Lambda, DynamoDB, API Gateway, CloudWatch Logs, or Bedrock control-plane egress. No access keys, session tokens, or identity details were read or printed. The bucket and API ID do not exist yet, and this template has not been applied.

## Change-set commands for a later approved deploy

These commands are a runbook only; none has been executed. The package step is local:

```sh
python deploy/package_lambda.py
python deploy/validate_template.py
cfn-lint -t template.json deploy/artifact-bucket.template.json
sam validate --template-file template.json --region ap-south-1 --lint
sam build --template-file template.json
```


The dedicated bucket is a separate stack. Review its exact change set before creating it:

```sh
aws cloudformation create-change-set --stack-name portfolio-field-notes-deploy-artifacts --change-set-name artifact-bucket-review --change-set-type CREATE --template-body file://deploy/artifact-bucket.template.json --region ap-south-1
aws cloudformation describe-change-set --stack-name portfolio-field-notes-deploy-artifacts --change-set-name artifact-bucket-review --region ap-south-1 --query '{StackId:StackId,ChangeSetId:ChangeSetId,Status:Status,Changes:Changes[].ResourceChange.{Action:Action,LogicalResourceId:LogicalResourceId,ResourceType:ResourceType,Replacement:Replacement}}'
```

Confirm the stack name is exactly `portfolio-field-notes-deploy-artifacts` and that the only resource change is the dedicated S3 bucket with no public policy. Execute it only after a separate approval:

```sh
aws cloudformation execute-change-set --stack-name portfolio-field-notes-deploy-artifacts --change-set-name artifact-bucket-review --region ap-south-1
```

After the artifact bucket has been separately created and its exact hostname allowlisted, stage a SAM change set without execution:

```sh
sam deploy --template-file template.json --stack-name portfolio-rag --region ap-south-1 --s3-bucket portfolio-field-notes-deploy-402116777353-ap-south-1 --s3-prefix sam-artifacts/portfolio-rag --capabilities CAPABILITY_IAM --parameter-overrides CorsOrigin=https://satya00089.github.io DailyRequestLimit=5 --no-execute-changeset
```

Use the exact change-set ARN returned by SAM and review only the named `portfolio-rag` stack:

```sh
aws cloudformation describe-change-set --stack-name portfolio-rag --change-set-name <exact-returned-change-set-arn> --query '{StackId:StackId,ChangeSetId:ChangeSetId,Status:Status,Changes:Changes[].ResourceChange.{Action:Action,LogicalResourceId:LogicalResourceId,ResourceType:ResourceType,Replacement:Replacement}}'
```

Review every add/modify/replace/delete, the exact stack ID, the CORS origin, and `DailyRequestLimit=5`; reject unexpected resources or replacements. Execution is a separate approved action:

```sh
aws cloudformation execute-change-set --stack-name portfolio-rag --change-set-name <exact-reviewed-change-set-arn>
```

## Guardrail variable cost estimate

The native Guardrail evaluates the two user-side tagged blocks, not the trusted plain-text system instruction. The evidence block is bounded to 13,559 characters (13,500 context plus its label; 14 text units) and the question block to 1,025 characters (1,000 question plus its label; 2 text units). The accepted final output is bounded to 2,000 characters (2 output units), for 18 units per request. At AWS's published rates of $0.15 per 1,000 content-filter text units and $0.10 per 1,000 sensitive-information text units, this is at most **$0.0045 per request**. At the stack's default 5/day, that is **about $0.70/month** (150 requests); selecting the maximum 20/day would be about $2.70/month. These are filter-only estimates; model inference, API Gateway, Lambda, DynamoDB, S3, and logs are separate. The latest bounded live GPT-OSS check used 364 input and 239 output model tokens, but its token totals do not replace the character-based guardrail ceiling. No live Guardrail inference was run for this package.

AWS pricing source: <https://aws.amazon.com/bedrock/pricing/> (Guardrails: $0.15/1,000 text units for content filters, $0.10/1,000 for sensitive information; a text unit is up to 1,000 characters). Pricing can change; re-check before any deployment.

## AWS references

- Guardrail resources: <https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-bedrock-guardrail.html>
- Prompt-attack filter semantics: <https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-prompt-attack.html>
- `guardContent` in Converse: <https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-use-converse-api.html>
- Immutable numeric versions: <https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-bedrock-guardrailversion.html>
- IAM guardrail enforcement: <https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-permissions-id.html>
- SAM HTTP API: <https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/sam-resource-httpapi.html>
- GPT-OSS 20B Guardrails support: <https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html>
- Bedrock Guardrails pricing: <https://aws.amazon.com/bedrock/pricing/>
