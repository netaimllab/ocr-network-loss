"""Unpack numerical oracle-crop records and verify their hashes."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for engine in ("paddle", "trocr"):
    base = ROOT / "data/oracle" / f"gtrec_{engine}_sroie"
    manifest = json.loads(base.with_name(base.name+"_manifest.json").read_text())
    source = base.with_name(base.name+"_samples.jsonl.gz")
    target = base.with_name(base.name+"_samples.jsonl")
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["gzip_sha256"]:
        raise ValueError("compressed numerical records changed")
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != manifest["output_sha256"]:
            raise ValueError("existing unpacked records changed")
        continue
    digest = hashlib.sha256()
    with gzip.open(source, "rb") as reader, target.open("xb") as writer:
        for block in iter(lambda: reader.read(1024*1024), b""):
            digest.update(block)
            writer.write(block)
    if digest.hexdigest() != manifest["output_sha256"]:
        raise ValueError("unpacked numerical records changed")
print("NUMERICAL ORACLE RECORDS VERIFIED")
