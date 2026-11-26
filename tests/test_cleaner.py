from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import cleaner  # noqa: E402
from agents._io import read_jsonl, write_jsonl  # noqa: E402


def test_cleaner_dedupe_normalizes_and_drops_short(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    raw_dir.mkdir()
    clean_dir.mkdir()

    rows = [
        {"id": "1", "text": "  SAME Text Here.  "},
        {"id": "2", "text": "same text here."},
        {"id": "3", "text": "x"},
        {"id": "4", "text": ""},
    ]
    write_jsonl(raw_dir / "corpus.jsonl", rows)

    config = {
        "run_id": "test-run",
        "paths": {"raw_dir": str(raw_dir), "clean_dir": str(clean_dir)},
        "cleaner": {
            "min_chars": 5,
            "max_chars": 500,
            "lowercase": True,
            "strip_extra_whitespace": True,
            "dedupe": True,
        },
    }
    cleaner.run(config)

    out = read_jsonl(clean_dir / "corpus.jsonl")
    stats = json.loads((clean_dir / "stats.json").read_text(encoding="utf-8"))

    assert len(out) == 1
    assert out[0]["text"] == "same text here."
    assert stats["input_rows"] == 4
    assert stats["output_rows"] == 1
    assert stats["dropped"]["duplicate"] == 1
    assert stats["dropped"]["too_short"] == 1
    assert stats["dropped"]["missing_text"] == 1