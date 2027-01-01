# Portfolio assistant API and Field Notes indexer

FastAPI API for bounded answers from a public structured résumé and published Field Notes. The static portfolio and its deterministic résumé/notes CLI commands do not depend on this API.

## Local development

Use the workspace's existing Python environment or install `requirements.txt`. Bedrock Runtime calls use boto3 and the standard AWS credential chain with SigV4, including when `AWS_BEARER_TOKEN_BEDROCK` happens to be present in the environment. The app never reads that bearer token. Local development can use an authorized short-lived AWS profile or role; Lambda uses its execution role.

Required when invoking the model or vectors:

- `BEDROCK_REGION=ap-south-1`
- `S3_VECTOR_BUCKET=portfolio-field-notes`
- `S3_VECTOR_INDEX=portfolio-titan-v2`
- `BEDROCK_CHAT_MODEL_ID=openai.gpt-oss-20b-1:0` (default; configurable per environment)

## Assistant guardrails

Local deployments may omit a native Bedrock Guardrail while developing. To pin one, set both `BEDROCK_GUARDRAIL_ID` and a numeric `BEDROCK_GUARDRAIL_VERSION`; the API sends that pair only with the chat Converse request. In production (`APP_ENV=production` or Lambda), guardrails are required and missing, partial, or malformed configuration fails closed with a safe 503 before model inference. Titan embeddings are not sent guardrail parameters because Titan Text Embeddings V2 does not support them.

The local safety checks normalize Unicode and detect a bounded set of high-confidence prompt-attack and credential patterns. They also reject model output containing email or phone numbers, credential assignments, URLs, markup links, prompt references, or forged source IDs. These checks are heuristic defense layers and do not replace the fixed untrusted-context prompt or the native Bedrock Guardrail.

Health checks do not require credentials: `GET /api/health`. `POST /api/query` accepts a bounded question. Queries about the résumé use `api/public_resume.json` directly and never embed the résumé. Note-specific queries embed the question and retrieve only published-note vectors whose key, slug, metadata revision and content match the publication bundle. Provider errors use safe structured messages; they never return SDK exception text.

## Published notes and index

`portfolio/src/config/fieldNotes.json` is the only approved publication manifest. `content/published_notes.json` is its generated backend package. It starts empty. Only reviewed, public notes belong in the canonical manifest; demo fixtures are separate and are never synchronized. Validate drift without writing, then sync explicitly:

```sh
python scripts/sync_published_notes.py       # validate + dry-run drift report
python scripts/sync_published_notes.py --check
python scripts/sync_published_notes.py --sync
```

The validator rejects invalid calendar dates, duplicate slugs, unknown note references, unsafe URLs, raw HTML, and oversized or malformed content before it writes anything. The indexer rejects the same publication issues.

The résumé projection is generated from the current portfolio's `PORTFOLIO_INFO` and `siteSettings.json` using an explicit public-field allowlist. From `portfolio/`, run `npm run sync:public-resume` for a dry-run drift report, `npm run sync:public-resume -- --check` to fail on drift, or `npm run sync:public-resume -- --sync` to write `api/public_resume.json`. Contact details, avatars and project links are not exported.

Run a local, no-network dry run:

```sh
python scripts/index_notes.py
```

The indexer is restricted to `portfolio-field-notes/portfolio-titan-v2`, uses stable `note:<slug>` keys and content revisions, skips unchanged notes, and caps each mutation batch at 10 bounded records. `--apply` only upserts; stale keys are preserved. Deletion, including an empty-manifest prune, requires the separate `--confirm-prune` flag with `--apply`. It snapshots exact owned vectors, verifies planned postconditions, and rolls back only observed changes to attempted keys. **Use one writer at a time:** serialize manifest sync and index operations, and do not run another indexer or note writer against the package/index until verification or rollback has completed. `index_portfolio.py` and `migrate_mongo_to_s3.py` are compatibility aliases for this notes-only tool. Résumé vector ingestion from the retired Mongo/portfolio pipeline is disabled.

For a global production daily request cap, configure `RATE_LIMIT_MODE=s3`, `RATE_LIMIT_BUCKET`, and `RATE_LIMIT_EXPECTED_BUCKET_OWNER`. The adapter reserves one of fifteen deterministic daily UTC slots with an atomic `PutObject` using `IfNoneMatch="*"`; it has no `GetObject`, database, overwrite, or delete permission. It fails closed when a reservation outcome is uncertain. Without production configuration, only local development uses an in-process limiter.

## Checks

```sh
PYTHONPATH=. pytest -q
```

Automated tests use local fakes and do not call AWS. The existing real synthetic vector test was run separately with an exact disposable key and cleanup verification; do not repeat it as part of normal testing.

See [DEPLOYMENT_PLAN.md](./DEPLOYMENT_PLAN.md) for the un-applied Lambda/API Gateway/IAM, quota, CORS, and Guardrails plan, and [EVALUATION.md](./EVALUATION.md) for the credential-free evaluation rubric. No AWS resources or policies are changed by this repository.
