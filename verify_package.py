"""Check that package files match their recorded hashes; do not rerun analyses."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "package_manifest.json").read_text())
for name, expected in manifest["files"].items():
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"missing or unsafe package member: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"package member changed: {name}")
print(f"PACKAGE HASH CHECK PASS: {len(manifest['files'])} files")
