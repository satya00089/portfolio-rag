"""Incrementally index public, published Field Notes only.

Dry-run is the default. `--apply` targets only the dedicated portfolio notes
bucket/index and only vectors with stable keys `note:<slug>` whose metadata
marks them as owned Field Notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BUCKET = "portfolio-field-notes"
EXPECTED_INDEX = "portfolio-titan-v2"
KEY_PATTERN = re.compile(r"^note:([a-z0-9]+(?:-[a-z0-9]+)*)$")
CATEGORIES = {"AI Engineering", "Cloud & Infrastructure", "System Design", "Builds", "Lessons Learned"}
MAX_NOTE_CHARS = 12000
MAX_NOTES = 10000
# Ten worst-case UTF-8 note payloads stay comfortably below the API request
# size ceiling while remaining far below S3 Vectors' count limit.
API_BATCH_SIZE = 10


def load_notes(path: Path | None = None) -> list[dict[str, Any]]:
    source = path or Path(__import__("os").getenv("PUBLISHED_NOTES_PATH", ROOT / "content" / "published_notes.json"))
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"version", "notes"} or raw.get("version") != 1 or not isinstance(raw.get("notes"), list):
        raise ValueError("Published notes file must use schema version 1 and contain a notes list")
    notes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in raw["notes"]:
        if not isinstance(value, dict):
            raise ValueError("Each published note must be an object")
        if set(value) != {"slug", "title", "date", "category", "summary", "body", "minutes", "sources"}:
            raise ValueError("Published note has missing or unsupported fields")
        slug = value.get("slug")
        title = value.get("title")
        note_date = value.get("date")
        category = value.get("category")
        summary = value.get("summary")
        body = value.get("body")
        minutes = value.get("minutes")
        if not isinstance(slug, str) or not KEY_PATTERN.fullmatch(f"note:{slug}"):
            raise ValueError("Every note needs a lowercase, URL-safe slug")
        if slug in seen:
            raise ValueError(f"Duplicate published note slug: {slug}")
        seen.add(slug)
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 180:
            raise ValueError(f"Invalid title for note {slug}")
        if not isinstance(note_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", note_date):
            raise ValueError(f"Invalid ISO date for note {slug}")
        try:
            date.fromisoformat(note_date)
        except ValueError as exc:
            raise ValueError(f"Invalid calendar date for note {slug}") from exc
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category for note {slug}")
        if not isinstance(summary, str) or len(summary.strip()) > 500:
            raise ValueError(f"Invalid summary for note {slug}")
        if not isinstance(body, str) or not body.strip() or len(body) > MAX_NOTE_CHARS:
            raise ValueError(f"Invalid body for note {slug}")
        if not isinstance(minutes, int) or isinstance(minutes, bool) or not 1 <= minutes <= 60:
            raise ValueError(f"Invalid reading time for note {slug}")
        if re.search(r"<\s*/?\s*[a-zA-Z][^>]*>", body):
            raise ValueError(f"Raw HTML is not allowed in note {slug}")
        sources = value.get("sources", [])
        if not isinstance(sources, list) or len(sources) > 20:
            raise ValueError(f"Invalid source list for note {slug}")
        for source_item in sources:
            if not isinstance(source_item, dict) or set(source_item) - {"label", "url", "noteSlug"} or not isinstance(source_item.get("label"), str) or not 1 <= len(source_item["label"].strip()) <= 180:
                raise ValueError(f"Invalid source in note {slug}")
            link_slug = source_item.get("noteSlug")
            if link_slug is not None and (not isinstance(link_slug, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", link_slug)):
                raise ValueError(f"Invalid note source slug in {slug}")
            url = source_item.get("url")
            if url is not None:
                if not isinstance(url, str):
                    raise ValueError(f"Invalid source URL in {slug}")
                from urllib.parse import urlsplit
                if len(url) > 2048 or any(ord(char) < 32 for char in url):
                    raise ValueError(f"Invalid source URL in {slug}")
                parsed = urlsplit(url)
                try:
                    port = parsed.port
                except ValueError as exc:
                    raise ValueError(f"Invalid source URL port in {slug}") from exc
                if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or (port is not None and not 1 <= port <= 65535):
                    raise ValueError(f"Source URLs must be credential-free HTTPS in {slug}")
        notes.append({
            "slug": slug,
            "title": title.strip(),
            "date": note_date,
            "category": category,
            "summary": summary.strip(),
            "body": body.strip(),
            "minutes": minutes,
            "sources": sources,
        })
        if len(notes) > MAX_NOTES:
            raise ValueError(f"Published notes exceed the {MAX_NOTES} note safety limit")
    known = {note["slug"] for note in notes}
    for note in notes:
        for source_item in note["sources"]:
            if source_item.get("noteSlug") and source_item["noteSlug"] not in known:
                raise ValueError(f"Published note {note['slug']} references an unknown note slug")
    return notes


def note_text(note: dict[str, Any]) -> str:
    return f"{note['title']}\n{note['category']}\n{note['summary']}\n\n{note['body']}"[:MAX_NOTE_CHARS]


def revision(note: dict[str, Any]) -> str:
    normalized = {key: note[key] for key in ("slug", "title", "date", "category", "summary", "body", "minutes", "sources")}
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def vector_item(note: dict[str, Any], embedding: list[float]) -> dict[str, Any]:
    rev = revision(note)
    meta_json = json.dumps({"kind": "field-note", "slug": note["slug"], "revision": rev, "date": note["date"], "category": note["category"]}, separators=(",", ":"))
    return {
        "key": f"note:{note['slug']}",
        "data": {"float32": embedding},
        "metadata": {
            "kind": "field-note", "slug": note["slug"], "title": note["title"],
            "date": note["date"], "category": note["category"], "minutes": note["minutes"], "revision": rev,
            "text": note_text(note), "meta_json": meta_json,
        },
    }


def all_vectors(client: Any) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    token = None
    while True:
        args: dict[str, Any] = {"vectorBucketName": EXPECTED_BUCKET, "indexName": EXPECTED_INDEX, "maxResults": 1000, "returnMetadata": True, "returnData": False}
        if token:
            args["nextToken"] = token
        page = client.list_vectors(**args)
        for vector in page.get("vectors", []):
            if isinstance(vector, dict) and isinstance(vector.get("key"), str):
                found[vector["key"]] = vector
        token = page.get("nextToken")
        if not token:
            return found


def get_snapshots(client: Any, keys: list[str]) -> dict[str, dict[str, Any]]:
    snapshots: dict[str, dict[str, Any]] = {}
    for start in range(0, len(keys), 100):
        page = client.get_vectors(
            vectorBucketName=EXPECTED_BUCKET,
            indexName=EXPECTED_INDEX,
            keys=keys[start:start + 100],
            returnData=True,
            returnMetadata=True,
        )
        for value in page.get("vectors", []):
            if isinstance(value, dict) and isinstance(value.get("key"), str):
                snapshots[value["key"]] = value
    return snapshots


def put_batches(client: Any, vectors: list[dict[str, Any]]) -> None:
    for start in range(0, len(vectors), API_BATCH_SIZE):
        client.put_vectors(vectorBucketName=EXPECTED_BUCKET, indexName=EXPECTED_INDEX, vectors=vectors[start:start + API_BATCH_SIZE])


def delete_batches(client: Any, keys: list[str]) -> None:
    for start in range(0, len(keys), API_BATCH_SIZE):
        client.delete_vectors(vectorBucketName=EXPECTED_BUCKET, indexName=EXPECTED_INDEX, keys=keys[start:start + API_BATCH_SIZE])


def restore_exact(client: Any, snapshots: dict[str, dict[str, Any]], new_keys: list[str]) -> bool:
    """Best-effort transaction rollback using only exact note-owned keys."""
    if snapshots:
        put_batches(client, list(snapshots.values()))
    if new_keys:
        delete_batches(client, new_keys)
    check = get_snapshots(client, list(snapshots) + new_keys)
    return all(check.get(key) == snapshots.get(key) for key in snapshots) and all(key not in check for key in new_keys)


def sync_notes(notes: list[dict[str, Any]], *, apply: bool = False, confirm_prune: bool = False, client: Any = None, embedder=None) -> dict[str, Any]:
    if len(notes) > MAX_NOTES:
        raise ValueError(f"Published notes exceed the {MAX_NOTES} note safety limit")
    if not apply:
        return {"published": len(notes), "upserts": len(notes), "deletes": 0, "stale": 0, "upsert_keys": [f"note:{note['slug']}" for note in notes], "delete_keys": []}
    import os
    if os.getenv("S3_VECTOR_BUCKET", EXPECTED_BUCKET) != EXPECTED_BUCKET or os.getenv("S3_VECTOR_INDEX", EXPECTED_INDEX) != EXPECTED_INDEX:
        raise ValueError("This indexer is restricted to the dedicated Field Notes bucket and index")
    if client is None:
        from api.main import get_vector_client
        client = get_vector_client()
    if embedder is None:
        from api.main import embed_query
        embedder = embed_query
    index_info = client.get_index(vectorBucketName=EXPECTED_BUCKET, indexName=EXPECTED_INDEX).get("index", {})
    if index_info.get("dataType") != "float32" or index_info.get("dimension") != 1024 or index_info.get("distanceMetric") != "cosine":
        raise ValueError("Target index must be float32/1024/cosine")
    existing = all_vectors(client)
    owned: dict[str, dict[str, Any]] = {}
    for key, value in existing.items():
        match = KEY_PATTERN.fullmatch(key)
        metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
        if match and metadata.get("kind") == "field-note" and metadata.get("slug") == match.group(1):
            owned[key] = value
    by_slug = {note["slug"]: note for note in notes}
    desired_keys = {f"note:{slug}" for slug in by_slug}
    for key in desired_keys:
        if key in existing and key not in owned:
            raise ValueError("A target note key exists but is not marked as Field Notes; refusing to overwrite it")
    stale_keys = sorted(set(owned) - desired_keys)
    delete_keys = stale_keys if confirm_prune else []
    current_keys = sorted(desired_keys & set(owned))
    current_snapshots = get_snapshots(client, current_keys + stale_keys)
    if set(current_snapshots) != set(current_keys + stale_keys):
        raise RuntimeError("Could not safely snapshot every owned vector; no writes attempted")
    snapshots = {key: current_snapshots[key] for key in current_keys + stale_keys}
    to_upsert: list[dict[str, Any]] = []
    for note in notes:
        key = f"note:{note['slug']}"
        if owned.get(key, {}).get("metadata", {}).get("revision") == revision(note):
            continue
        embedding = embedder(note_text(note))
        if not isinstance(embedding, list) or len(embedding) != 1024 or any(not isinstance(value, (int, float)) for value in embedding):
            raise ValueError(f"Embedding validation failed for {note['slug']}")
        item = vector_item(note, embedding)
        if len(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 100_000:
            raise ValueError(f"Vector payload is too large for {note['slug']}")
        to_upsert.append(item)
    summary = {"published": len(notes), "upserts": len(to_upsert), "deletes": len(delete_keys), "stale": len(stale_keys), "upsert_keys": [item["key"] for item in to_upsert], "delete_keys": delete_keys}
    if not to_upsert and not delete_keys:
        return summary
    attempted_put_keys: list[str] = []
    attempted_delete_keys: list[str] = []
    try:
        for start in range(0, len(to_upsert), API_BATCH_SIZE):
            batch = to_upsert[start:start + API_BATCH_SIZE]
            attempted_put_keys.extend(item["key"] for item in batch)
            client.put_vectors(vectorBucketName=EXPECTED_BUCKET, indexName=EXPECTED_INDEX, vectors=batch)
        for start in range(0, len(delete_keys), API_BATCH_SIZE):
            batch = delete_keys[start:start + API_BATCH_SIZE]
            attempted_delete_keys.extend(batch)
            client.delete_vectors(vectorBucketName=EXPECTED_BUCKET, indexName=EXPECTED_INDEX, keys=batch)
        # Read back only the exact keys this sync intended to change. A successful
        # SDK response alone does not prove the persisted revision or deletion.
        changed_keys = attempted_put_keys
        expected_absent = attempted_delete_keys
        if changed_keys or expected_absent:
            verified = get_snapshots(client, changed_keys + expected_absent)
            expected = {item["key"]: item for item in to_upsert}
            if any(verified.get(key, {}).get("metadata", {}).get("revision") != item["metadata"]["revision"] for key, item in expected.items()):
                raise RuntimeError("Post-write verification found a missing or incorrect note revision")
            if any(key in verified for key in expected_absent):
                raise RuntimeError("Post-write verification found a stale note key still present")
    except Exception:
        try:
            # First read exact target keys to resolve an uncertain mutation outcome.
            after = get_snapshots(client, attempted_put_keys + attempted_delete_keys)
            old_for_rollback: dict[str, dict[str, Any]] = {}
            newly_added: list[str] = []
            for key in attempted_put_keys:
                current = after.get(key)
                previous = snapshots.get(key)
                if previous is not None and current != previous:
                    old_for_rollback[key] = previous
                elif previous is None and current is not None:
                    newly_added.append(key)
            for key in attempted_delete_keys:
                if key not in after:
                    old_for_rollback[key] = snapshots[key]
            # Restore any old values and remove only new keys that were observed.
            if old_for_rollback or newly_added:
                if old_for_rollback:
                    put_batches(client, list(old_for_rollback.values()))
                if newly_added:
                    delete_batches(client, newly_added)
                check = get_snapshots(client, list(old_for_rollback) + newly_added)
                if any(check.get(key) != snapshots[key] for key in old_for_rollback) or any(key in check for key in newly_added):
                    raise RuntimeError("exact-key rollback state did not match its snapshot")
        except Exception as rollback_error:
            raise RuntimeError(f"Index operation failed; exact-key rollback verification failed ({type(rollback_error).__name__})") from None
        raise RuntimeError("Index operation failed; exact-key rollback was attempted") from None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Index published Field Notes only; dry-run unless --apply is supplied.")
    parser.add_argument("--apply", action="store_true", help="write vectors in the dedicated Field Notes index")
    parser.add_argument("--confirm-prune", action="store_true", help="explicitly authorize deletion of stale owned note keys; requires --apply")
    args = parser.parse_args()
    if args.confirm_prune and not args.apply:
        parser.error("--confirm-prune requires --apply")
    notes = load_notes()
    if args.apply:
        summary = sync_notes(notes, apply=True, confirm_prune=args.confirm_prune)
        print(f"Applied published Field Notes sync: upsert keys={summary['upsert_keys']}; stale owned keys={summary['stale']}; deleted keys={summary['delete_keys']}.")
    else:
        summary = sync_notes(notes)
        print(f"Dry run: exact upsert keys={summary['upsert_keys']}; no AWS calls or writes were made. Use --apply to upsert; stale deletions require the separate --confirm-prune flag.")


if __name__ == "__main__":
    main()
