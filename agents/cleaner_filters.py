from __future__ import annotations

import re
from typing import Any

_EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    re.IGNORECASE,
)
_PHONE = re.compile(
    r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b",
)


def scrub_pii(
    text: str,
    *,
    scrub_email: bool = True,
    scrub_phone: bool = True,
    email_token: str = "[EMAIL]",
    phone_token: str = "[PHONE]",
) -> tuple[str, bool]:
    """Return scrubbed text and whether any substitution occurred."""
    changed = False
    if scrub_email:
        new, n = _EMAIL.subn(email_token, text)
        text = new
        changed = changed or n > 0
    if scrub_phone:
        new, n = _PHONE.subn(phone_token, text)
        text = new
        changed = changed or n > 0
    return text, changed


def language_allowed(text: str, allowed: list[str], min_prob: float) -> tuple[bool, str | None, float | None]:
    """
    Return (allowed, detected_lang, prob).
    Requires langdetect when called.
    """
    try:
        from langdetect import DetectorFactory, detect_langs

        DetectorFactory.seed = 0
        hits = detect_langs(text)
    except ImportError as e:
        raise RuntimeError(
            "cleaner.language_filter.enabled requires langdetect. pip install langdetect"
        ) from e

    if not hits:
        return False, None, None

    best = hits[0]
    lang = str(best.lang).lower()
    prob = float(best.prob)
    ok = lang in {a.lower() for a in allowed} and prob >= min_prob
    return ok, lang, prob