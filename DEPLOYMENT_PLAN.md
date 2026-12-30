# Portfolio assistant deployment plan (not applied)

This is a review plan only. No AWS resources or policies were created or changed.

## Runtime shape

- Deploy the FastAPI app as a Python 3.12 Lambda in `ap-south-1` behind an API Gateway **HTTP API**.
- Routes: `GET /api/health` and `POST /api/query`; no vector write route is exposed to the public API.
- Set `BEDROCK_AUTH_MODE=iam` in Lambda and omit `AWS_BEARER_TOKEN_BEDROCK`. The runtime uses the Lambda execution role with Bedrock Runtime SDK calls. Local development can keep the existing API-key path.
- Keep staging and live functions, API IDs, environment variables, logs, and deployment approvals separate. Both point only at the named portfolio bucket/index unless a future reviewed staging index is explicitly provisioned.
- The public API reads a bounded public résumé JSON file directly. The vector index contains published note content only. `portfolio/src/config/fieldNotes.json` is the sole approved publication manifest. Run `python scripts/sync_published_notes.py --check` for drift or `--sync` to produce the backend package. The sync validator reads neither demo fixtures nor drafts and preserves exact validated content/revision parity.
- `api/public_resume.json` is projected from the portfolio's live `PORTFOLIO_INFO` and `siteSettings.json` by `npm run sync:public-resume` in the portfolio repo. The exporter allowlists public résumé fields and excludes contact/private data, images, links, and the HaveToCome project. Use `--check` in a no-write mode and `--sync` only after reviewing its allowlist.

## Network and IAM scope

Attach a dedicated Lambda execution role with no write permissions in the query runtime:

- S3 Vectors: `s3vectors:GetIndex` and `s3vectors:QueryVectors` on the exact `portfolio-field-notes/portfolio-titan-v2` index ARN.
- Bedrock Runtime: `bedrock:InvokeModel` for Titan Text Embeddings V2 and the `global.openai.gpt-6-luna` inference profile. Include the default project resource required by the model card.
- Global cross-Region policy: add the model resources required by the current AWS global inference profile policy, including applicable destination model ARNs and the organization’s `aws:RequestedRegion` handling. Review the AWS model card and global cross-Region IAM guidance before granting anything.
- Do not attach `s3vectors:PutVectors`, `s3vectors:DeleteVectors`, bucket-policy, index-management, IAM, or infrastructure permissions to the online query role. Run the offline publisher/indexer under a separate reviewed identity.
- For the global daily cap, provision a DynamoDB table with string partition key `pk` and TTL enabled on numeric `expiresAt`. Grant the query role only `dynamodb:UpdateItem` on that exact table ARN. Configure `RATE_LIMIT_MODE=dynamodb` and `RATE_LIMIT_TABLE=<exact-table-name>`; the API fails closed with 503 if the mode/table/adapter is unavailable. Production without explicit limiter configuration fails closed; local development without production markers keeps its explicitly local in-process limiter.
- No long-lived AWS access keys or Bedrock bearer token in deployed Lambda settings.

## Request and budget controls

- Preserve the app’s input cap (1,000 characters), retrieval cap (4 notes), response cap (360 tokens), per-call timeout, and safe generic provider errors.
- Enforce a global 20 requests/UTC-day ceiling with the atomic DynamoDB day counter and TTL, keyed by date and maintained by a conditional increment. Return 429 once the cap is reached; if DynamoDB is unavailable, fail closed before model or vector calls.
- Set Lambda reserved concurrency to 2 (review before changing) and API Gateway route throttling to a small burst/rate limit. Set a Bedrock model invocation quota alarm and log only request status, duration, and safe error class; never log prompts, API keys, headers, full provider messages, or source bodies.
- Configure HTTP API CORS to the exact portfolio origin and `localhost` only for a separately enabled staging/dev environment. Do not use `*` or credentials.
- Keep an explicit manual deployment approval between staging validation and any live release.

## Index publication

`python scripts/sync_published_notes.py` is a no-write validation/dry run; `--check` fails on source/package drift and `--sync` copies only the approved portfolio manifest into the backend package after full schema validation. `python scripts/index_notes.py` is a no-network dry run. `--apply` upserts only; stale owned keys are preserved unless the separate `--confirm-prune` flag is also supplied. The indexer uses bounded 10-record API batches and payload-size checks, stable `note:<slug>` keys and revisions, snapshots exact owned keys, verifies planned postconditions, and rolls back only observed changes to attempted keys. **Use a single writer:** run manifest sync and index publication sequentially, and keep all other note/index writers stopped until verification or rollback completes. Do not run it as part of hosted CI or deployment.

## Review sources

- [GPT-6 Luna model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html)
- [Global cross-Region inference IAM policy](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)

