from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._io import ensure_dir, with_run_id, write_json, write_jsonl
from .collector_sources import ingest_text_sources, load_seed_jsonl, merge_corpora


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_rows(collector_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seed_file = collector_cfg.get("seed_file")
    sources_dir = collector_cfg.get("sources_dir")
    sources_glob = str(collector_cfg.get("sources_glob", "*.txt"))
    strategy = str(collector_cfg.get("ingest_strategy", "seed_then_sources")).lower()

    seed_rows: list[dict[str, Any]] = []
    folder_rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"strategy": strategy}

    if seed_file:
        src = Path(seed_file)
        if not src.exists():
            raise FileNotFoundError(f"Collector seed file not found: {src}")
        seed_rows = load_seed_jsonl(src)
        meta["seed_file"] = str(src.as_posix())
        meta["seed_rows"] = len(seed_rows)

    if sources_dir:
        folder = Path(sources_dir)
        folder_rows = ingest_text_sources(folder, sources_glob)
        meta["sources_dir"] = str(folder.as_posix())
        meta["sources_glob"] = sources_glob
        meta["folder_rows"] = len(folder_rows)

    if strategy == "seed_only":
        rows = seed_rows
    elif strategy == "sources_only":
        rows = folder_rows
    elif strategy == "seed_then_sources":
        rows = merge_corpora(seed_rows, folder_rows)
    else:
        raise ValueError(
            "collector.ingest_strategy must be seed_only | sources_only | seed_then_sources, "
            f"got {strategy!r}"
        )

    if not rows:
        rows = [
            {"id": "syn-1", "text": "Sample line one.", "source": "synthetic"},
            {"id": "syn-2", "text": "Sample line two.", "source": "synthetic"},
        ]
        meta["fallback_synthetic"] = True

    meta["total_rows"] = len(rows)
    return rows, meta


def run(config: dict[str, Any]) -> None:
    """Dataset Collector: JSONL seed, optional folder ingest, manifest."""
    paths = config["paths"]
    raw_dir = Path(paths["raw_dir"])
    ensure_dir(raw_dir)

    collector_cfg = config.get("collector", {})
    corpus_path = raw_dir / "corpus.jsonl"
    manifest_path = raw_dir / "manifest.json"

    rows, ingest_meta = _collect_rows(collector_cfg)
    write_jsonl(corpus_path, rows)

    created_at = datetime.now(timezone.utc).isoformat()
    content_hash = _sha256_file(corpus_path)

    manifest: dict[str, Any] = {
        "stage": "collector",
        "created_at": created_at,
        "row_count": len(rows),
        "corpus_path": str(corpus_path.as_posix()),
        "content_sha256": content_hash,
        "ingest": ingest_meta,
        "extra": collector_cfg.get("manifest_extra", {}),
    }
    write_json(manifest_path, with_run_id(config, manifest))