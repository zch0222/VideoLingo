"""Normalise public artifact descriptors to the frozen ``ArtifactOut`` shape.

The worker sideband may report raw relative paths, while the persisted status
and the public SSE ``status.artifacts`` must always be ``ArtifactOut`` objects
(R23).  Both :mod:`vl_server.pty_runner` and :mod:`vl_server.executor` use this
single function so every exit path agrees.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

VIDEO_SUFFIXES = frozenset({"mp4", "mov", "avi", "mkv", "flv", "wmv", "webm"})
AUDIO_SUFFIXES = frozenset({"wav", "mp3", "flac", "m4a", "ogg", "opus", "aac"})
SUBTITLE_SUFFIXES = frozenset({"srt", "ass", "ssa", "vtt"})
ARTIFACT_KINDS = frozenset({"subtitle", "video", "audio", "log"})
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _kind_for(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    if suffix in SUBTITLE_SUFFIXES:
        return "subtitle"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    return "log"


def _normalise_existing(item: Mapping[str, Any]) -> dict[str, Any] | None:
    name = str(item.get("name") or "")
    kind = str(item.get("kind") or "")
    if not name or kind not in ARTIFACT_KINDS:
        return None
    try:
        size_bytes = max(0, int(item.get("size_bytes") or 0))
        mtime = float(item.get("mtime") or 0.0)
    except (TypeError, ValueError):
        return None
    sha256 = item.get("sha256")
    if not (isinstance(sha256, str) and _SHA256.fullmatch(sha256)):
        sha256 = None
    return {
        "name": name,
        "kind": kind,
        "size_bytes": size_bytes,
        "sha256": sha256.lower() if sha256 else None,
        "mtime": mtime,
        "is_placeholder": bool(item.get("is_placeholder", False)),
        "available": bool(item.get("available", True)),
    }


def artifact_entries(
    task_dir: Path, paths: Iterable[str | Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return ``ArtifactOut`` dicts for paths or already-normalised mappings.

    String entries keep the S8 containment defence: a symlink or any resolved
    path outside ``<task_dir>/output`` is dropped.
    """
    entries: list[dict[str, Any]] = []
    task_dir = Path(task_dir)
    output_root = (task_dir / "output").resolve()
    for item in paths:
        if isinstance(item, Mapping):
            normalised = _normalise_existing(item)
            if normalised is not None:
                entries.append(normalised)
            continue
        relative = str(item)
        if not relative:
            continue
        raw = task_dir / relative
        if raw.is_symlink():
            continue
        try:
            path = raw.resolve()
        except OSError:
            continue
        if not path.is_relative_to(output_root) or not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": path.name,
                "kind": _kind_for(path),
                "size_bytes": int(stat.st_size),
                "sha256": None,
                "mtime": float(stat.st_mtime),
                "is_placeholder": False,
                "available": True,
            }
        )
    return entries


__all__ = ["ARTIFACT_KINDS", "artifact_entries"]
