import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

DRIVER = Path(__file__).parents[1] / "scripts/array_revision_generate.py"
FROZEN_DRIVER_SHA256 = "8a18fb9ede368988476aba3f950b9e64928895246927d63e60b4f1593d10c057"


def test_distributed_driver_preserves_frozen_bytes():
    assert hashlib.sha256(DRIVER.read_bytes()).hexdigest() == FROZEN_DRIVER_SHA256


def test_source_guard_accepts_exact_source_and_rejects_changed_file(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("generation_guard", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    copied = tmp_path / "scripts/array_revision_generate.py"
    copied.parent.mkdir()
    shutil.copyfile(DRIVER, copied)
    conditions = tmp_path / "conditions.py"
    conditions.write_text("# Test fixture\n")
    manifest = tmp_path / "source_manifest.json"
    files = {str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (copied, conditions)}
    manifest.write_text(json.dumps({"files": files}))
    monkeypatch.setattr(driver.conditions, "__file__", str(conditions))
    assert driver.source_identity(tmp_path) == hashlib.sha256(manifest.read_bytes()).hexdigest()
    conditions.write_text("# Changed test fixture\n")
    with pytest.raises(ValueError, match="source snapshot hash mismatch"):
        driver.source_identity(tmp_path)
