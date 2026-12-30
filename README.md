# Portfolio assistant API and Field Notes indexer

FastAPI API for bounded answers from a public structured résumé and published Field Notes. The static portfolio and its deterministic résumé/notes CLI commands do not depend on this API.

## Local development

Use the workspace's existing Python environment or install `requirements.txt`. Copy no real secrets into files. The runtime supports the existing local `AWS_BEARER_TOKEN_BEDROCK` API-key path; production is intended to use a Lambda execution role with `BEDROCK_AUTH_MODE=iam` and no bearer token.

Required when invoking the model or vectors:

- `BEDROCK_REGION=ap-south-1`
- `BEDROCK_AUTH_MODE=api-key` locally with an authorized bearer key, or `iam` when using AWS SDK credentials
- `S3_VECTOR_BUCKET=portfolio-field-notes`
- `S3_VECTOR_INDEX=portfolio-titan-v2`
- `BEDROCK_CHAT_MODEL_ID=global.openai.gpt-6-luna`

Health checks do not require credentials: `GET /api/health`. `POST /api/query` accepts a bounded question. Queries about the résumé use `api/public_resume.json` directly and never embed the résumé. Note-specific queries embed the question and retrieve only published-note vectors whose key, slug, metadata revision and content match the publication bundle. Provider errors use safe structured messages; they never return SDK exception text.

## Published notes and index

`content/published_notes.json` is the backend's publication bundle. It starts empty. Only reviewed, public notes belong here; do not place drafts or secrets in it. Keep it synchronized with `portfolio/src/config/fieldNotes.json` when a note is approved. Markdown is rendered without raw HTML in the portfolio. The indexer rejects raw HTML, invalid categories/slugs, oversized content and unsafe source URLs.

Run a local, no-network dry run:

```sh
python scripts/index_notes.py
```

The indexer is restricted to `portfolio-field-notes/portfolio-titan-v2`, uses stable `note:<slug>` keys and content revisions, skips unchanged notes, and deletes only stale keys that it can verify as `kind=field-note`. It snapshots exact owned vectors and attempts exact-key rollback on an uncertain write/delete. `--apply` writes to AWS and is intentionally separate from build/deploy; review its target and content before using it. `index_portfolio.py` and `migrate_mongo_to_s3.py` are compatibility aliases for this notes-only dry-run tool. Résumé vector ingestion from the retired Mongo/portfolio pipeline is disabled.

## Checks

```sh
PYTHONPATH=. pytest -q
```

Automated tests use local fakes and do not call AWS. The existing real synthetic vector test was run separately with an exact disposable key and cleanup verification; do not repeat it as part of normal testing.

See [DEPLOYMENT_PLAN.md](./DEPLOYMENT_PLAN.md) for the un-applied Lambda/API Gateway/IAM, quota, CORS and staging/live plan. No AWS resources or policies are changed by this repository.
