# Portfolio assistant SAM package

This package is the reviewable AWS SAM/CloudFormation release definition. The first `portfolio-field-notes` stack attempt rolled back before Lambda creation: its explicit concurrency reservation would have left fewer than AWS's required 10 unreserved executions. No API is currently deployed. CloudFormation reports the daily quota table as the only retained stack resource; see the recovery gate below before another deployment.

## Build and validate locally

From the backend repository root:

```sh
python deploy/package_lambda.py
python deploy/validate_template.py
cfn-lint -t template.json
sam validate --template-file template.json --region ap-south-1 --lint
sam build --template-file template.json
```

`package_lambda.py` copies only the API modules, the public résumé projection, the published-note manifest, the note schema helper, and the pinned Lambda dependency lock into `deploy/build/lambda-src`. It prints a deterministic hash over sorted file hashes. `deploy/build/` and `.aws-sam/` are ignored by Git. The package builder removes any `__pycache__` and `.pyc` files before writing its manifest. SAM build installs the pinned dependencies in `requirements-lambda.txt`; no AWS access is required for the local build.

Deployment is separate from local packaging. The SAM package does not create or modify an S3 bucket, and `--resolve-s3` is not used. Use a verified private general-purpose bucket in `ap-south-1`; do not use the S3 Vectors bucket or the public portfolio asset bucket. The read-only checker below verifies only the named bucket's region, default encryption, all four bucket public-access block flags, and policy public status; it never lists bucket names or objects. The deployment identity needs metadata read access on that exact bucket and object `GetObject`, `PutObject`, and `AbortMultipartUpload` only under the chosen artifact prefix. Do not attach those permissions to the Lambda runtime role.

## Stack controls

- Python 3.12 Lambda, Mangum adapter, 30 second timeout, 512 MiB, no explicit reserved concurrency, and 14 day CloudWatch log retention. Leaving reserved concurrency unset preserves the account's unreserved pool; AWS may reject a reservation that would leave fewer than 10 unreserved executions.
- API Gateway HTTP API exposes only `GET /api/health` and `POST /api/query`. One exact HTTPS CORS origin is configured. Stage throttling is 1 request/second with a burst of 2, alongside the atomic global daily quota (default 5).
- DynamoDB uses one `pk` string, on-demand billing, TTL on `expiresAt`, and retain-on-stack-delete. `DailyRequestLimit` is a validated stack parameter from 1 through 20, defaults to 5, and drives the conditional atomic UTC-day counter. The 20-request ceiling is available only by explicitly selecting 20. The execution role can only call `UpdateItem` on this table.
- The runtime role can query the existing `portfolio-field-notes/portfolio-titan-v2` index and read its contract, embed with Titan Text Embeddings V2, invoke GPT-OSS 20B, apply one exact Bedrock Guardrail, and write streams in its own log group. It has no vector write, index-management, IAM, or infrastructure permissions.
- The Guardrail resource enables high-strength input prompt-attack filtering, medium content filters, and blocks email, phone, and physical-address PII on input and output. Prompt-attack output evaluation is explicitly disabled with `OutputStrength: NONE`, `OutputEnabled: false`, and `OutputAction: NONE`, matching the service's input-only prompt-attack policy. It does not filter `NAME`, so public résumé name facts remain answerable. CloudFormation creates an immutable numeric version; `GetAtt` values for its `GuardrailId` and `Version` populate the function environment. IAM allows GPT-OSS only when `bedrock:GuardrailIdentifier` equals that exact ARN plus numeric version, and explicitly denies missing/mismatched identifiers. Titan has a separate unconditioned embedding permission and is not sent through the chat Guardrail.
- With a native Guardrail configured, the trusted system instruction stays plain text. Only the bounded evidence and question are separately labeled user-side `guardContent` blocks, with `grounding_source` and `query` qualifiers. Every untrusted evidence and query character is in those guarded blocks.
- The app fails closed if the daily limiter or numeric Guardrail configuration is missing. It continues to keep public résumé answers direct and static Field Notes available without calling a model.

The daily quota limits admitted valid requests, not raw HTTP traffic. Malformed or oversized bodies are rejected before the DynamoDB limiter and do not invoke Bedrock or S3 Vectors, but requests that reach API Gateway and Lambda can still incur request and execution charges. A valid request after the daily limit reaches Lambda and makes a conditional DynamoDB `UpdateItem`; that rejected check can still incur DynamoDB request billing, while the handler returns 429 before vector or model calls. API Gateway throttling reduces accepted bursts but is not a hard spending ceiling: it does not prevent all ingress or processing cost for traffic that reaches the gateway.

## Failed stack recovery gate

CloudFormation reports stack `portfolio-field-notes` as `ROLLBACK_COMPLETE`. Its only retained resource is DynamoDB table `portfolio-field-notes-daily-quota`, created at `2026-12-30T19:49:49Z`; the Lambda, role, log group, Guardrail, and Guardrail version are `DELETE_COMPLETE`. Do not retry stack creation while the rollback stack exists.

Before cleanup, use an authorized AWS environment to call `DescribeTable` for the exact table name and verify its key, billing mode, TTL, and whether it has data. Then, only after explicit cleanup approval, delete the rollback stack record (the table has `DeletionPolicy: Retain`, so stack deletion preserves it), wait for stack deletion to finish, and delete the exact table only if the read-only check confirms it is empty and unused. Verify its removal before staging the updated template. Do not delete or adopt the retained table without that verification and approval. This workspace currently lacks direct egress to `dynamodb.ap-south-1.amazonaws.com` and `lambda.ap-south-1.amazonaws.com`; the read-only table and Lambda account-concurrency checks were not performed here.

## Egress needed for a future SAM deploy

CloudFormation and the regional S3 endpoint are required for change sets and artifact upload. Regional path-style S3 requests use `s3.ap-south-1.amazonaws.com`; do not bypass an enforced network restriction. The exact generated API host is needed for post-deploy smoke checks. Direct `DescribeTable` and Lambda account-concurrency checks require `dynamodb.ap-south-1.amazonaws.com` and `lambda.ap-south-1.amazonaws.com`; those hosts are not currently in this workspace's effective allowlist.

## Change-set commands for a later approved deploy

After the retained table has been verified and cleanup is explicitly approved, these commands prepare a later change set; do not run deployment commands before that gate:

```sh
python deploy/package_lambda.py
python deploy/validate_template.py
cfn-lint -t template.json
sam validate --template-file template.json --region ap-south-1 --lint
sam build --template-file template.json
```


Verify the existing bucket before staging the SAM change set. The command below is read-only and must use the exact existing bucket name:

```sh
python deploy/check_artifact_bucket.py <verified-existing-bucket-name>
```

If the bucket check passes and its existing deployment-role permissions are confirmed, use that exact bucket name in `--s3-bucket`. After a suitable existing bucket has been verified and its exact hostname allowlisted, stage a SAM change set without execution:

```sh
sam deploy --template-file template.json --stack-name portfolio-field-notes --region ap-south-1 --s3-bucket <verified-private-ap-south-1-bucket> --s3-prefix portfolio --capabilities CAPABILITY_IAM --parameter-overrides CorsOrigin=https://satya00089.github.io DailyRequestLimit=5 --no-execute-changeset
```

Use the exact change-set ARN returned by SAM and review only the named `portfolio-rag` stack:

```sh
aws cloudformation describe-change-set --stack-name portfolio-rag --change-set-name <exact-returned-change-set-arn> --query '{StackId:StackId,ChangeSetId:ChangeSetId,Status:Status,Changes:Changes[].ResourceChange.{Action:Action,LogicalResourceId:LogicalResourceId,ResourceType:ResourceType,Replacement:Replacement}}'
```

Review every add/modify/replace/delete, the exact stack ID `portfolio-field-notes`, the CORS origin, `DailyRequestLimit=5`, and the verified bucket prefix. Reject unexpected resources or replacements. The change set must not create or modify any S3 bucket. Execution is a separate approved action:

```sh
aws cloudformation execute-change-set --stack-name portfolio-field-notes --change-set-name <exact-reviewed-change-set-arn>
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
