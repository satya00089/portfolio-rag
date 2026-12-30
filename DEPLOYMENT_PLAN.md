# Portfolio assistant deployment plan (not applied)

This is a review plan only. No AWS resources or policies were created or changed.

The separate SAM/CloudFormation release candidate is in `template.json`; use `python deploy/package_lambda.py`, `python deploy/validate_template.py`, and the local deployment tests before reviewing it. See `deploy/README.md` for stack, egress, IAM, and cost details. SAM requires a verified existing private general-purpose artifact bucket in `ap-south-1`; the `s3_bucket` field in `samconfig.example.toml` is an explicit placeholder. No bucket is provisioned or modified by this repository.

## Runtime shape

- Deploy the FastAPI app as a Python 3.12 Lambda in `ap-south-1` behind an API Gateway **HTTP API**.
- Routes: `GET /api/health` and `POST /api/query`; no vector write route is exposed to the public API.
- Use boto3 Bedrock Runtime Converse and InvokeModel with standard SigV4 credentials. Lambda uses only its execution role; do not add a Bedrock bearer token or OpenAI key. Keep `BEDROCK_CHAT_MODEL_ID` configurable, with `openai.gpt-oss-20b-1:0` as the current default and no automatic fallback.
- Keep staging and live functions, API IDs, environment variables, logs, and deployment approvals separate. Both point only at the named portfolio bucket/index unless a future reviewed staging index is explicitly provisioned.
- The public API reads a bounded public résumé JSON file directly. The vector index contains published note content only. `portfolio/src/config/fieldNotes.json` is the sole approved publication manifest. Run `python scripts/sync_published_notes.py --check` for drift or `--sync` to produce the backend package. The sync validator reads neither demo fixtures nor drafts and preserves exact validated content/revision parity.
- `api/public_resume.json` is projected from the portfolio's live `PORTFOLIO_INFO` and `siteSettings.json` by `npm run sync:public-resume` in the portfolio repo. The exporter allowlists public résumé fields and excludes contact/private data, images, links, and the HaveToCome project. Use `--check` in a no-write mode and `--sync` only after reviewing its allowlist.

## Network and IAM scope

Attach a dedicated Lambda execution role with no write permissions in the query runtime:

- S3 Vectors: `s3vectors:GetIndex` and `s3vectors:QueryVectors` on the exact `portfolio-field-notes/portfolio-titan-v2` index ARN.
- Bedrock Runtime: grant `bedrock:InvokeModel` only for Titan Text Embeddings V2 (`arn:aws:bedrock:ap-south-1::foundation-model/amazon.titan-embed-text-v2:0`) and GPT-OSS 20B (`arn:aws:bedrock:ap-south-1::foundation-model/openai.gpt-oss-20b-1:0`). Converse maps to the InvokeModel permission. The tested regional SigV4 request did not require an additional Bedrock project resource; do not add a project grant unless the target Lambda account's policy specifically requires one. Do not grant Luna or other model/profile resources. This plan does not apply IAM.
- GPT-OSS is called as the Mumbai regional model ID, without a global inference profile. Do not add cross-Region model resources or routing permissions.
- Configure `BEDROCK_GUARDRAIL_ID` and the immutable numeric `BEDROCK_GUARDRAIL_VERSION` in production. The API fails closed for missing or malformed guardrail configuration in production. Grant `bedrock:ApplyGuardrail` only on the exact guardrail ARN, and keep `bedrock:InvokeModel` limited to the two exact foundation-model ARNs above. Add a `bedrock:GuardrailIdentifier` condition for the exact guardrail ARN and numeric version so IAM also rejects model calls that omit or change the configured guardrail. Do not grant `bedrock:CreateGuardrail`, `bedrock:UpdateGuardrail`, `bedrock:CreateGuardrailVersion`, or listing permissions to the query role. No guardrail is created or IAM policy is applied by this repository.
- Do not attach `s3vectors:PutVectors`, `s3vectors:DeleteVectors`, bucket-policy, index-management, IAM, or infrastructure permissions to the online query role. Run the offline publisher/indexer under a separate reviewed identity.
- For the global daily cap, provision a DynamoDB table with string partition key `pk` and TTL enabled on numeric `expiresAt`. Grant the query role only `dynamodb:UpdateItem` on that exact table ARN. Configure `RATE_LIMIT_MODE=dynamodb` and `RATE_LIMIT_TABLE=<exact-table-name>`; the API fails closed with 503 if the mode/table/adapter is unavailable. Production without explicit limiter configuration fails closed; local development without production markers keeps its explicitly local in-process limiter.
- No long-lived AWS access keys or Bedrock bearer token in deployed Lambda settings.

## Request and budget controls

- Preserve the app’s input cap (1,000 characters), retrieval cap (4 notes), response cap (384 tokens), low reasoning effort, single request with no SDK retry/fallback, per-call timeout, and safe generic provider errors. Only final text blocks are returned; reasoning blocks are discarded and incomplete output fails safely.
- Enforce a global daily UTC request ceiling with the atomic DynamoDB day counter and TTL, keyed by date and maintained by a conditional increment. The stack parameter defaults to 5/day and permits a maximum of 20/day; keep the default unless a higher cap is separately approved. Return 429 once the configured cap is reached; if DynamoDB is unavailable, fail closed before model or vector calls.
- Leave Lambda reserved concurrency unset so deployment does not reduce the account's unreserved pool below AWS's minimum of 10. Use API Gateway stage throttling at 1 request/second with a burst of 2, plus the atomic 5/day application quota. These controls limit admitted work, not all ingress cost: malformed requests rejected in Lambda can still incur API Gateway and Lambda request/duration charges; valid over-quota requests additionally reach a conditional DynamoDB check, but neither path calls vector retrieval or Bedrock. Set a Bedrock model invocation quota alarm and log only request status, duration, and safe error class; never log prompts, API keys, headers, full provider messages, or source bodies.
- Configure HTTP API CORS to the exact portfolio origin and `localhost` only for a separately enabled staging/dev environment. Do not use `*` or credentials.
- Keep an explicit manual deployment approval between staging validation and any live release.

## Guardrail policy proposal

- Prompt attacks: enable Bedrock prompt-attack detection and block high-confidence attacks. The system prompt labels both the question and retrieved résumé/note text as untrusted evidence; no tools are exposed. The local Unicode-normalized detector blocks a bounded set of known patterns before inference and filters clearly malicious or credential-bearing note text, but is heuristic and is not a security boundary by itself.
- Content: use application-appropriate high-severity harmful-content filters and deny topics for requests to reveal hidden prompts, private/unpublished information, credentials, or unrelated sensitive personal details. Let the assistant answer supported public career facts and published-note questions.
- Secrets and PII: block credential-like values and private email/phone/address output. Keep contact fields out of résumé context. Do not blanket-block `NAME`; the public résumé name and career facts are intentional allowed content.
- Output and citations: return only final text, discard reasoning blocks, and keep links/source IDs server-attached from validated public sources. The app rejects arbitrary URLs, Markdown links, email addresses, credential assignments, prompt references, and model-supplied citation IDs.
- Enable the native guardrail only with an explicitly pinned numeric version. Guardrail interventions return one friendly fixed response and never cause an automatic second model call. Do not enable tracing in production responses or logs because traces may contain the original text.
- A live guardrail smoke test is a release gate after a version is configured and the least-privilege permission is approved. Do not create a paid guardrail or make IAM changes as part of this local implementation.

## Index publication

`python scripts/sync_published_notes.py` is a no-write validation/dry run; `--check` fails on source/package drift and `--sync` copies only the approved portfolio manifest into the backend package after full schema validation. `python scripts/index_notes.py` is a no-network dry run. `--apply` upserts only; stale owned keys are preserved unless the separate `--confirm-prune` flag is also supplied. The indexer uses bounded 10-record API batches and payload-size checks, stable `note:<slug>` keys and revisions, snapshots exact owned keys, verifies planned postconditions, and rolls back only observed changes to attempted keys. **Use a single writer:** run manifest sync and index publication sequentially, and keep all other note/index writers stopped until verification or rollback completes. Do not run it as part of hosted CI or deployment.

## Review sources

- [Amazon Bedrock Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)
- [Amazon Bedrock model invocation permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/security_iam_id-based-policy-examples.html#allow-invoke-model)
- [GPT-OSS 20B model card and guardrail support](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html)
- [Use Guardrails with Converse](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-use-converse-api.html)
- [Enforce guardrail use with IAM conditions](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-permissions-id.html)

