from __future__ import annotations

from pathlib import Path
from typing import Any

from ._io import read_jsonl


def ingest_text_sources(
    sources_dir: Path,
    glob_pattern: str = "*.txt",
) -> list[dict[str, Any]]:
    if not sources_dir.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for path in sorted(sources_dir.glob(glob_pattern)):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            source_rel = path.relative_to(sources_dir).as_posix()
        except ValueError:
            source_rel = path.name
        rows.append(
            {
                "id": f"file-{path.stem}",
                "text": text,
                "source": source_rel,
                "source_kind": "text_file",
            }
        )
    return rows


def load_seed_jsonl(seed_path: Path) -> list[dict[str, Any]]:
    return read_jsonl(seed_path)


def merge_corpora(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group in groups:
        out.extend(group)
    return out