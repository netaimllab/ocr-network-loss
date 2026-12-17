from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Iterator, NoReturn

import yaml  # type: ignore[import-untyped]


def _reject_nonfinite_json(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant is prohibited: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number is prohibited: {value}")
    return parsed


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    item: dict[str, Any] = {}
    for key, value in pairs:
        if key in item:
            raise ValueError(f"duplicate JSON object key is prohibited: {key}")
        item[key] = value
    return item


def strict_json_loads(payload: str) -> Any:
    return json.loads(
        payload,
        parse_constant=_reject_nonfinite_json,
        parse_float=_parse_finite_float,
        object_pairs_hook=_object_without_duplicate_keys,
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping: {path}")
    return data


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def stable_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        data = strict_json_loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON object {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return data


def write_json(path: str | Path, data: dict[str, Any]) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return out


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read and validate JSON objects one row at a time."""
    source = Path(path)
    if not source.exists():
        return
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = strict_json_loads(line)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid JSONL row {source}:{line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL row must be an object: {source}:{line_number}")
            yield item


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, sort_keys=True, default=str, allow_nan=False) + "\n"
            )
    return out


def copy_config(config_path: str | Path, output_dir: str | Path) -> Path:
    source = Path(config_path)
    target = ensure_dir(output_dir) / "config.yaml"
    if source.exists():
        shutil.copy2(source, target)
    return target


def write_stage_artifacts(
    *,
    output_dir: str | Path,
    rows: list[dict[str, Any]],
    stage: str,
    config_path: str | Path | None,
    config: dict[str, Any],
    extra_summary: dict[str, Any] | None = None,
) -> Path:
    out = ensure_dir(output_dir)
    config_hash = stable_hash(config)
    stamped_rows = []
    for row in rows:
        merged = {
            "stage": stage,
            "config_hash": config_hash,
            "wallclock_seconds": row.get("wallclock_seconds", 0.0),
            **row,
        }
        stamped_rows.append(merged)
    write_jsonl(out / "metrics.jsonl", stamped_rows)
    if config_path is not None:
        copy_config(config_path, out)
    write_json(
        out / "summary.json",
        {
            "stage": stage,
            "row_count": len(stamped_rows),
            "config_hash": config_hash,
            "synthetic_fixture": any(bool(r.get("synthetic_fixture")) for r in stamped_rows),
            "created_unix": time.time(),
            **(extra_summary or {}),
        },
    )
    return out


def find_metric_files(inputs: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("metrics.jsonl")))
            files.extend(sorted(path.rglob("metrics.parquet")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for file in files:
        resolved = file.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(file)
    return unique


def read_table(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(source).to_dict(orient="records")
    if source.suffix == ".jsonl":
        return read_jsonl(source)
    if source.suffix == ".csv":
        import csv

        with source.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"unsupported table format: {path}")


def write_table(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    target = Path(path)
    if target.suffix == ".parquet":
        import pandas as pd

        ensure_dir(target.parent)
        pd.DataFrame(rows).to_parquet(target, index=False)
        return target
    if target.suffix == ".csv":
        import csv

        ensure_dir(target.parent)
        fieldnames = sorted({key for row in rows for key in row})
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return target
    return write_jsonl(target, rows)
