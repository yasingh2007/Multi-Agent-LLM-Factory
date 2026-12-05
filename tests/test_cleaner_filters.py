from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.cleaner_filters import scrub_pii  # noqa: E402


def test_scrub_pii_email_and_phone():
    text = "Reach us at user@example.com or 555-123-4567 today."
    out, changed = scrub_pii(text)
    assert changed
    assert "[EMAIL]" in out
    assert "[PHONE]" in out
    assert "user@example.com" not in out


def test_scrub_pii_noop():
    text = "No sensitive fields in this line."
    _, changed = scrub_pii(text)
    assert changed is False