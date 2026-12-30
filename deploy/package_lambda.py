"""Create the minimal, deterministic source tree consumed by SAM build."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deploy" / "build" / "lambda-src"


def build_package(output: Path = OUTPUT) -> dict[str, str]:
    output = Path(output).resolve()
    allowed_root = (ROOT / "deploy" / "build").resolve()
    if output != allowed_root and allowed_root not in output.parents:
        raise ValueError("Package output must stay under deploy/build")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for relative in ("api", "content", "scripts"):
        (output / relative).mkdir()
    for source in sorted((ROOT / "api").glob("*.py")):
        shutil.copyfile(source, output / "api" / source.name)
    for relative in ("api/public_resume.json", "content/published_notes.json", "scripts/index_notes.py"):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / "requirements-lambda.txt", output / "requirements.txt")
    # Keep generated artifacts deterministic even if a previous local build or
    # compile step left Python bytecode under a copied source directory.
    for cache_dir in sorted(output.rglob("__pycache__"), reverse=True):
        shutil.rmtree(cache_dir)
    for bytecode in output.rglob("*.pyc"):
        bytecode.unlink()
    entries = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        if path.name == "package-manifest.json":
            continue
        entries[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"schema": 1, "files": entries}
    (output / "package-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return entries


if __name__ == "__main__":
    files = build_package()
    print(f"Prepared {len(files)} files in {OUTPUT.relative_to(ROOT)}")
    print("Package SHA256:", hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
