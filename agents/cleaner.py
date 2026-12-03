from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._io import read_jsonl, with_run_id, write_json, write_jsonl
from .cleaner_filters import language_allowed, scrub_pii


def _norm(text: str, lowercase: bool, strip_ws: bool) -> str:
    if lowercase:
        text = text.lower()
    if strip_ws:
        text = re.sub(r"\s+", " ", text.strip())
    return text


def run(config: dict[str, Any]) -> None:
    """Dataset Cleaner: normalize, dedupe, filter, optional PII scrub and language gate."""
    paths = config["paths"]
    clean_cfg = config.get("cleaner", {})

    raw_path = Path(paths["raw_dir"]) / "corpus.jsonl"
    clean_dir = Path(paths["clean_dir"])
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_path = clean_dir / "corpus.jsonl"
    stats_path = clean_dir / "stats.json"

    rows = read_jsonl(raw_path)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    dropped: dict[str, int] = {
        "too_short": 0,
        "too_long": 0,
        "duplicate": 0,
        "missing_text": 0,
        "non_english": 0,
    }
    pii_scrubbed_rows = 0

    min_chars = int(clean_cfg.get("min_chars", 1))
    max_chars = int(clean_cfg.get("max_chars", 100_000))
    lowercase = bool(clean_cfg.get("lowercase", False))
    strip_ws = bool(clean_cfg.get("strip_extra_whitespace", True))
    dedupe = bool(clean_cfg.get("dedupe", True))

    pii_cfg = clean_cfg.get("pii", {})
    pii_enabled = bool(clean_cfg.get("pii_scrub", False) or pii_cfg)
    lang_cfg = clean_cfg.get("language_filter", {})
    lang_enabled = bool(lang_cfg.get("enabled", False))
    allowed_langs = list(lang_cfg.get("allowed", ["en"]))
    min_lang_prob = float(lang_cfg.get("min_prob", 0.8))

    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            dropped["missing_text"] += 1
            continue

        if pii_enabled:
            text, pii_hit = scrub_pii(
                text,
                scrub_email=bool(pii_cfg.get("email", True)),
                scrub_phone=bool(pii_cfg.get("phone", True)),
                email_token=str(pii_cfg.get("email_token", "[EMAIL]")),
                phone_token=str(pii_cfg.get("phone_token", "[PHONE]")),
            )
            if pii_hit:
                pii_scrubbed_rows += 1

        normalized = _norm(text, lowercase, strip_ws)

        if lang_enabled:
            ok, detected, prob = language_allowed(normalized, allowed_langs, min_lang_prob)
            if not ok:
                dropped["non_english"] += 1
                continue
            row_meta = {"detected_language": detected, "language_prob": prob}
        else:
            row_meta = {}

        if len(normalized) < min_chars:
            dropped["too_short"] += 1
            continue
        if len(normalized) > max_chars:
            dropped["too_long"] += 1
            continue
        key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if dedupe and key in seen:
            dropped["duplicate"] += 1
            continue
        if dedupe:
            seen.add(key)

        new_row = {**row, "text": normalized}
        if row_meta:
            new_row.setdefault("meta", {})
            if isinstance(new_row["meta"], dict):
                new_row["meta"].update(row_meta)
        out.append(new_row)

    write_jsonl(clean_path, out)

    stats = {
        "stage": "cleaner",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_rows": len(rows),
        "output_rows": len(out),
        "dropped": dropped,
        "pii_scrubbed_rows": pii_scrubbed_rows,
        "pii_scrub_enabled": pii_enabled,
        "language_filter_enabled": lang_enabled,
        "clean_path": str(clean_path.as_posix()),
    }
    write_json(stats_path, with_run_id(config, stats))