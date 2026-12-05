from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.collector_sources import ingest_text_sources, merge_corpora  # noqa: E402


def test_ingest_text_sources(tmp_path: Path):
    src = tmp_path / "sources"
    src.mkdir()
    (src / "a.txt").write_text("First document.", encoding="utf-8")
    (src / "b.txt").write_text("Second document.", encoding="utf-8")
    rows = ingest_text_sources(src, "*.txt")
    assert len(rows) == 2
    assert {r["id"] for r in rows} == {"file-a", "file-b"}


def test_merge_corpora_order():
    rows = merge_corpora([{"id": "1"}], [{"id": "2"}])
    assert [r["id"] for r in rows] == ["1", "2"]