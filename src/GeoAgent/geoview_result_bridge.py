"""Shared result transport from computational workflows to GeoView."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import ensure_config

SCHEMA_VERSION = 1
RESULT_DIR_ENV = "GEOVIEW_RESULT_DIR"

_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")
_RUN_ID = re.compile(r"^[0-9]{8}T[0-9]{12}Z-[0-9a-f]{8}$")
_FIELD_STATE_KEYS = {
    "pressure",
    "saturations",
    "welldata",
    "wellnames",
    "dates",
}


@dataclass(frozen=True)
class SourceModelIdentity:
    path: Path
    size: int
    mtime_ns: int
    sha256: str

    def as_manifest(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class PublishedResult:
    run_id: str
    manifest_path: Path


class ResultBridgeError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def current_thread_id() -> str | None:
    """Bind publications to the owning conversation, including VSC step runs."""
    config = ensure_config()
    value = (config.get("metadata") or {}).get("session_thread") or (
        config.get("configurable") or {}
    ).get("thread_id")
    return str(value) if value else None


def resolve_result_directory() -> Path:
    raw_value = os.getenv(RESULT_DIR_ENV)
    if not raw_value:
        raise ResultBridgeError("invalid_result_dir", f"{RESULT_DIR_ENV} must be an absolute path")
    return _validate_result_directory(Path(raw_value))


def capture_source_model(path: str | Path) -> SourceModelIdentity:
    try:
        source = Path(path).resolve(strict=True)
        if not source.is_file():
            raise OSError("source model is not a file")
        before = source.stat()
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        after = source.stat()
    except (OSError, TypeError) as exc:
        raise ResultBridgeError("invalid_source", "The source model is unavailable") from exc
    if (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ResultBridgeError(
            "source_changed", "The source model changed while it was being read"
        )
    return SourceModelIdentity(
        path=source,
        size=after.st_size,
        mtime_ns=after.st_mtime_ns,
        sha256=digest.hexdigest(),
    )


def publish_field_states(
    *,
    result_directory: Path,
    workflow_id: str,
    source_model: SourceModelIdentity,
    states: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> PublishedResult:
    """Atomically publish field states for GeoView with the shared manifest."""
    if not _FIELD_STATE_KEYS.issubset(states):
        raise ResultBridgeError("invalid_artifact", "Field states are missing required fields")
    dates = states["dates"]
    if not isinstance(dates, (list, tuple)) or len(dates) < 2:
        raise ResultBridgeError(
            "invalid_artifact", "Field-state dates must contain at least two values"
        )

    _validate_identifier(workflow_id, "workflow_id")
    result_directory = _validate_result_directory(result_directory)
    current_source = capture_source_model(source_model.path)
    if current_source != source_model:
        raise ResultBridgeError("source_changed", "The source model changed during the workflow")

    results_directory = result_directory / "results"
    run_id = _new_run_id()
    staging_directory = results_directory / f".{run_id}.tmp"
    run_directory = results_directory / run_id
    published = False
    try:
        results_directory.mkdir(parents=True, exist_ok=True)
        staging_directory.mkdir()
        with (staging_directory / "states.pkl").open("wb") as stream:
            pickle.dump(dict(states), stream, protocol=pickle.HIGHEST_PROTOCOL)
        artifacts = {"states": "states.pkl"}
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "thread_id": current_thread_id(),
            "workflow_id": workflow_id,
            "run_id": run_id,
            "status": "ok",
            "error_code": None,
            "type": "field_states",
            "source_model": current_source.as_manifest(),
            "artifacts": artifacts,
            "summary": dict(summary),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        _write_json(staging_directory / "result.json", manifest)
        staging_directory.replace(run_directory)
        _write_pointer(results_directory / "latest.json", run_id)
        published = True
    except (OSError, pickle.PickleError, TypeError, ValueError) as exc:
        raise ResultBridgeError(
            "publication_failed", "The workflow result could not be published"
        ) from exc
    finally:
        if not published:
            shutil.rmtree(staging_directory, ignore_errors=True)
    return PublishedResult(run_id, run_directory / "result.json")


def read_published_summary(
    *,
    result_directory: Path,
    run_id: str,
    expected_workflow_id: str,
    expected_source_fingerprint: str,
) -> dict[str, Any]:
    """Read one trusted published summary without following ``latest.json``."""
    root = _validate_result_directory(result_directory)
    _validate_identifier(expected_workflow_id, "workflow_id")
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise ResultBridgeError("invalid_result", "Invalid result run_id")

    run_directory = (root / "results" / run_id).resolve(strict=False)
    results_directory = (root / "results").resolve(strict=False)
    if run_directory.parent != results_directory:
        raise ResultBridgeError("invalid_result", "Result path escapes its directory")

    try:
        manifest = json.loads((run_directory / "result.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ResultBridgeError("invalid_result", "Published result is unavailable") from exc
    if not isinstance(manifest, Mapping):
        raise ResultBridgeError("invalid_result", "Published result is invalid")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("run_id") != run_id
        or manifest.get("workflow_id") != expected_workflow_id
        or manifest.get("status") != "ok"
        or manifest.get("type") != "field_states"
    ):
        raise ResultBridgeError("invalid_result", "Published result contract mismatch")

    source_model = manifest.get("source_model")
    if (
        not isinstance(source_model, Mapping)
        or source_model.get("sha256") != expected_source_fingerprint
    ):
        raise ResultBridgeError(
            "source_mismatch", "Published result belongs to another source model"
        )
    summary = manifest.get("summary")
    if not isinstance(summary, Mapping):
        raise ResultBridgeError("invalid_result", "Published result has no summary")
    return dict(summary)


def _validate_identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ResultBridgeError("invalid_contract", f"Invalid {label}")


def _validate_result_directory(path: Path) -> Path:
    if not path.is_absolute():
        raise ResultBridgeError(
            "invalid_result_dir", "GeoView result directory must be an absolute path"
        )
    resolved = path.resolve(strict=False)
    if resolved.exists() and not resolved.is_dir():
        raise ResultBridgeError(
            "invalid_result_dir", "GeoView result path must identify a directory"
        )
    return resolved


def _new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{uuid4().hex[:8]}"


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_pointer(path: Path, run_id: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _write_json(temporary, {"run_id": run_id})
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
