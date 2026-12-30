# Portfolio assistant deployment plan (not applied)

This is a review plan only. No AWS resources or policies were created or changed.

## Runtime shape

- Deploy the FastAPI app as a Python 3.12 Lambda in `ap-south-1` behind an API Gateway **HTTP API**.
- Routes: `GET /api/health` and `POST /api/query`; no vector write route is exposed to the public API.
- Set `BEDROCK_AUTH_MODE=iam` in Lambda and omit `AWS_BEARER_TOKEN_BEDROCK`. The runtime uses the Lambda execution role with Bedrock Runtime SDK calls. Local development can keep the existing API-key path.
- Keep staging and live functions, API IDs, environment variables, logs, and deployment approvals separate. Both point only at the named portfolio bucket/index unless a future reviewed staging index is explicitly provisioned.
- The public API reads a bounded public résumé JSON file directly. The vector index contains published note content only. `content/published_notes.json` is the backend publication bundle; keep it synchronized with `portfolio/src/config/fieldNotes.json` when approved notes are added. Drafts must never enter either file.

## Network and IAM scope

Attach a dedicated Lambda execution role with no write permissions in the query runtime:

- S3 Vectors: `s3vectors:GetIndex` and `s3vectors:QueryVectors` on the exact `portfolio-field-notes/portfolio-titan-v2` index ARN.
- Bedrock Runtime: `bedrock:InvokeModel` for Titan Text Embeddings V2 and the `global.openai.gpt-6-luna` inference profile. Include the default project resource required by the model card.
- Global cross-Region policy: add the model resources required by the current AWS global inference profile policy, including applicable destination model ARNs and the organization’s `aws:RequestedRegion` handling. Review the AWS model card and global cross-Region IAM guidance before granting anything.
- Do not attach `s3vectors:PutVectors`, `s3vectors:DeleteVectors`, bucket-policy, index-management, IAM, or infrastructure permissions to the online query role. Run the offline publisher/indexer under a separate reviewed identity.
- No long-lived AWS access keys or Bedrock bearer token in deployed Lambda settings.

## Request and budget controls

- Preserve the app’s input cap (1,000 characters), retrieval cap (4 notes), response cap (360 tokens), per-call timeout, and safe generic provider errors.
- The in-process 20 requests/day guard is a local safety net, not a distributed Lambda quota. Before publishing, enforce a global 20/day ceiling with an atomic DynamoDB day counter and TTL, keyed by date and maintained by a single conditional increment. Return 429 once the cap is reached.
- Set Lambda reserved concurrency to 2 (review before changing) and API Gateway route throttling to a small burst/rate limit. Set a Bedrock model invocation quota alarm and log only request status, duration, and safe error class; never log prompts, API keys, headers, full provider messages, or source bodies.
- Configure HTTP API CORS to the exact portfolio origin and `localhost` only for a separately enabled staging/dev environment. Do not use `*` or credentials.
- Keep an explicit manual deployment approval between staging validation and any live release.

## Index publication

`python scripts/index_notes.py` is a no-network dry run. `--apply` is an offline publishing action that requires the dedicated bucket/index, reads only the published notes JSON, uses stable `note:<slug>` keys and revision hashes, and touches only vectors marked `kind=field-note`. It snapshots exact owned keys before mutation and attempts exact-key rollback if a put/delete operation fails. Review the dry-run plan and run against an isolated staging index before any live index sync. Do not run this script as part of hosted CI or deployment.

## Review sources

- [GPT-6 Luna model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html)
- [Global cross-Region inference IAM policy](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)

