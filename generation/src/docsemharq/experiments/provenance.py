"""Immutable environment and model-artifact provenance helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


def sha256_directory(path: str | Path) -> str:
    """Hash relative paths and bytes for every regular file in a directory tree."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {root}")
    digest = hashlib.sha256()
    files = sorted(candidate for candidate in root.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError(f"model directory is empty: {root}")
    for file_path in files:
        relative = file_path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def sha256_code_tree(path: str | Path) -> str:
    """Hash Python source paths and bytes while excluding generated caches/artifacts."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"source directory does not exist: {root}")
    files = sorted(
        candidate
        for candidate in root.rglob("*.py")
        if candidate.is_file() and "__pycache__" not in candidate.parts
    )
    if not files:
        raise ValueError(f"source directory contains no Python files: {root}")
    digest = hashlib.sha256()
    for file_path in files:
        relative = file_path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def command_output(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError as exc:
        return {"command": command, "returncode": None, "stdout": "", "stderr": str(exc)}
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def environment_snapshot(runtime_role: str = "joint") -> dict[str, Any]:
    """Capture the software/hardware fields required by generation protocol §10."""
    if runtime_role not in {"joint", "paddle", "trocr"}:
        raise ValueError("runtime_role must be joint, paddle, or trocr")
    try:
        from PIL import features

        pillow_features: dict[str, bool | str] = {
            feature: bool(features.check(feature))
            for feature in ("jpg", "jpg_2000", "webp")
        }
    except Exception as exc:  # pragma: no cover - remote diagnostics
        pillow_features = {"error": str(exc)}
    if runtime_role == "paddle":
        probe_source = (
            "import json,paddle; "
            "paddle.set_device('gpu:0'); "
            "value=float(paddle.ones([1]).sum().numpy()); "
            "print(json.dumps({'paddle_cuda_build': "
            "bool(paddle.device.is_compiled_with_cuda()), "
            "'paddle_device_count': int(paddle.device.cuda.device_count()), "
            "'paddle_probe_value': value}))"
        )
    elif runtime_role == "trocr":
        probe_source = (
            "import json,torch; "
            "value=float(torch.ones(1,device='cuda').sum().cpu()); "
            "print(json.dumps({'torch_cuda_available': bool(torch.cuda.is_available()), "
            "'torch_cuda_version': torch.version.cuda, "
            "'torch_device_count': int(torch.cuda.device_count()), "
            "'torch_probe_value': value}))"
        )
    else:
        probe_source = (
            "import json,paddle,torch; "
            "paddle.set_device('gpu:0'); "
            "paddle_value=float(paddle.ones([1]).sum().numpy()); "
            "torch_value=float(torch.ones(1,device='cuda').sum().cpu()); "
            "print(json.dumps({'paddle_cuda_build': "
            "bool(paddle.device.is_compiled_with_cuda()), "
            "'paddle_device_count': int(paddle.device.cuda.device_count()), "
            "'paddle_probe_value': paddle_value, "
            "'torch_cuda_available': bool(torch.cuda.is_available()), "
            "'torch_cuda_version': torch.version.cuda, "
            "'torch_device_count': int(torch.cuda.device_count()), "
            "'torch_probe_value': torch_value}))"
        )
    return {
        "runtime_role": runtime_role,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(
            (
                "numpy",
                "scipy",
                "scikit-learn",
                "Pillow",
                "paddlepaddle-gpu",
                "paddlepaddle",
                "paddleocr",
                "torch",
                "torchvision",
                "transformers",
            )
        ),
        "pillow_codec_features": pillow_features,
        "nvidia_smi": command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "gpu_runtime_probe": command_output(
            [sys.executable, "-c", probe_source]
        ),
        "git_head": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "pip_check": command_output([sys.executable, "-m", "pip", "check"]),
    }


def write_environment_snapshot(path: str | Path) -> None:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"provenance snapshot already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            environment_snapshot(), indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_source_hashes(codebase_root: str | Path) -> dict[str, str]:
    """Hash every code/specification input that defines a protocol run."""
    root = Path(codebase_root).resolve()
    return {
        "src": sha256_code_tree(root / "src"),
        "scripts": sha256_code_tree(root / "scripts"),
        "paper": sha256_code_tree(root / "paper"),
        "pyproject.toml": _sha256_file(root / "pyproject.toml"),
        "PROTOCOL.md": _sha256_file(root / "PROTOCOL.md"),
        "configs/evaluators.yaml": _sha256_file(root / "configs" / "evaluators.yaml"),
    }


def archive_provenance_inputs(
    run_dir: str | Path,
    gpu_lock: str | Path,
    environment: str | Path,
    *,
    namespace: str | None = None,
) -> dict[str, dict[str, str]]:
    """Copy immutable provenance inputs into a portable generation run directory."""
    destination = Path(run_dir) / "provenance"
    if namespace is not None:
        allowed = "abcdefghijklmnopqrstuvwxyz0123456789_-"
        if not namespace or any(char not in allowed for char in namespace):
            raise ValueError("provenance namespace contains invalid characters")
        destination /= namespace
    destination.mkdir(parents=True, exist_ok=True)
    output: dict[str, dict[str, str]] = {}
    for name, source_value in (
        ("requirements-gpu-lock.txt", gpu_lock),
        ("environment.json", environment),
    ):
        source = Path(source_value)
        if not source.is_file():
            raise FileNotFoundError(f"missing provenance input: {source}")
        target = destination / name
        source_hash = archive_file_immutable(source, target)
        output[name] = {"path": str(target), "sha256": source_hash}
    return output


def archive_file_immutable(source_value: str | Path, target_value: str | Path) -> str:
    """Copy one file atomically, or verify that the immutable copy is identical."""
    source = Path(source_value)
    target = Path(target_value)
    if not source.is_file():
        raise FileNotFoundError(f"missing archive input: {source}")
    source_hash = _sha256_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if _sha256_file(target) != source_hash:
            raise ValueError(f"archived file differs from source: {target}")
    else:
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    return source_hash
