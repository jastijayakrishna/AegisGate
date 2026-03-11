"""Text canonicalization for consistent PII detection.

Normalises input text so the same logical entity (e.g. a name written with
different whitespace or Unicode representations) is detected consistently
by the PII scanner.
"""

from __future__ import annotations

import re
import unicodedata


# Zero-width / invisible Unicode characters we strip.
_INVISIBLE_RE = re.compile(
    "["
    "\u200b"  # zero-width space
    "\u200c"  # zero-width non-joiner
    "\u200d"  # zero-width joiner
    "\ufeff"  # byte-order mark
    "\u00ad"  # soft hyphen
    "\u2060"  # word joiner
    "\u180e"  # Mongolian vowel separator
    "]"
)

_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def canonicalize(text: str) -> tuple[str, str]:
    """Return ``(canonicalized_text, original_text)``.

    The canonicalized form has:

    * Unicode NFC normalisation applied.
    * Zero-width / invisible characters removed.
    * Consecutive horizontal whitespace collapsed to a single space.

    The original text is always returned unchanged so callers can
    choose which to feed downstream.
    """
    if not text:
        return ("", "")

    original = text

    # 1. Unicode NFC — compose decomposed characters.
    out = unicodedata.normalize("NFC", text)

    # 2. Strip invisible / zero-width characters.
    out = _INVISIBLE_RE.sub("", out)

    # 3. Collapse runs of spaces/tabs (but preserve newlines).
    out = _MULTI_SPACE_RE.sub(" ", out)

    return (out, original)
