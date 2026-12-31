"""Validate and explicitly sync the portfolio's approved Field Notes manifest.

The portfolio checkout is the only publication source. Demo fixtures and drafts
are separate and are never read by this script.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from scripts.index_notes import load_notes

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT.parent / "portfolio" / "src" / "config" / "fieldNotes.json"
TARGET = ROOT / "content" / "published_notes.json"


def manifest_bytes(source: Path = CANONICAL) -> bytes:
    notes = load_notes(source)
    value = {"version": 1, "notes": notes}
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def check_drift(source: Path = CANONICAL, target: Path = TARGET) -> bool:
    expected = manifest_bytes(source)
    try:
        actual = target.read_bytes()
    except FileNotFoundError:
        actual = b""
    return actual != expected


def sync(source: Path = CANONICAL, target: Path = TARGET, *, write: bool = False) -> dict[str, object]:
    expected = manifest_bytes(source)  # validate fully before any write
    try:
        actual = target.read_bytes()
    except FileNotFoundError:
        actual = b""
    drift = actual != expected
    if write and drift:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(expected)
        os.replace(temporary, target)
    parsed = json.loads(expected)
    return {"notes": len(parsed["notes"]), "drift": drift, "written": bool(write and drift)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check or sync approved published notes from the portfolio manifest.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail with exit 1 if the backend package differs")
    mode.add_argument("--sync", action="store_true", help="write the validated manifest into the backend package")
    args = parser.parse_args()
    result = sync(write=args.sync)
    print(f"Published manifest: {result['notes']} notes; drift={result['drift']}; wrote={result['written']}.")
    if args.check and result["drift"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
