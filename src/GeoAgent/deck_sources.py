"""Fingerprint the deck and its ECLIPSE INCLUDE files before optimization."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from GeoAgent.geoview_result_bridge import ResultBridgeError, capture_source_model

_KEYWORD = re.compile(rb"\w+")


def _include_paths(stream: BinaryIO) -> Iterator[str]:
    for line in stream:
        line = line.partition(b"--")[0].strip()
        keyword = _KEYWORD.search(line)
        if keyword is None:
            continue
        if keyword.group().upper() != b"INCLUDE":
            continue
        if line.upper() != b"INCLUDE":
            raise ResultBridgeError("invalid_source", "Use a separate line for each INCLUDE path.")
        record = stream.readline().partition(b"--")[0].strip()
        if record.endswith(b"/"):
            record = record.rstrip(b"/").strip()
        elif stream.readline().partition(b"--")[0].strip() != b"/":
            raise ResultBridgeError("invalid_source", "An INCLUDE record has no closing slash.")
        if record.startswith(b"'") and record.endswith(b"'"):
            record = record[1:-1].strip()
        # Reject PATHS aliases and other quoting until their resolution is supported.
        if not record or any(char in record for char in (b"$", b"'", b'"')):
            raise ResultBridgeError("invalid_source", "The deck uses an unsupported INCLUDE path.")
        yield record.decode("utf-8").replace("\\", "/")


def capture_deck_sources(path: str | Path) -> list[dict[str, object]]:
    """Capture the root deck followed by each reachable source file once."""
    sources: dict[Path, dict[str, object]] = {}
    active: set[Path] = set()

    def visit(path: Path, base: Path | None = None) -> None:
        path = path.resolve(strict=True)
        if path in active or len(active) >= 64:
            raise ResultBridgeError(
                "invalid_source",
                "The deck has a circular or too deeply nested INCLUDE.",
            )
        if path in sources:
            return
        source = capture_source_model(path)
        sources[path] = source.as_manifest()
        active.add(path)
        # GeoEnergyIO resolves nested INCLUDEs relative to the root deck.
        base = path.parent if base is None else base
        with path.open("rb") as stream:
            for include in _include_paths(stream):
                visit(base / include, base)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (source.size, source.mtime_ns):
            raise ResultBridgeError(
                "source_changed", "A deck source changed while it was being read."
            )
        active.remove(path)

    try:
        visit(Path(path))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ResultBridgeError(
            "invalid_source", "The deck or an INCLUDE file is unavailable."
        ) from exc
    return list(sources.values())
