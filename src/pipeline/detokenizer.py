"""Detokenization for AegisGate.

Restores original entity values from tokenized text, supporting both
complete text and streamed SSE chunks.

Streaming support
-----------------
LLM providers often split responses across many SSE chunks.  A token like
``[PERSON_1]`` might arrive as ``[PERS`` in one chunk and ``ON_1]`` in the
next.  The :func:`detokenize_stream` function uses a small lookahead
buffer to handle this correctly.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.pipeline.tokenizer import TokenMap

logger = logging.getLogger("aegisgate.detokenizer")

# Matches our token format: [ENTITY_TYPE_N]
_TOKEN_RE = re.compile(r"\[([A-Z][A-Z0-9_]*_\d+)\]")

# Maximum conceivable token length (e.g. [DATABASE_CONNECTION_STRING_99]).
# Used to decide how much data to buffer in streaming mode.
_MAX_TOKEN_LEN = 48


# -----------------------------------------------------------------------
# Full-text detokenization
# -----------------------------------------------------------------------


def detokenize(text: str, token_map: "TokenMap") -> str:
    """Replace all tokens in *text* with their original values.

    Parameters
    ----------
    text:
        Text that may contain tokens like ``[PERSON_1]``.
    token_map:
        The :class:`TokenMap` produced during tokenization.

    Returns
    -------
    str
        Text with tokens replaced by original entity values.
    """
    if not text or token_map.size == 0:
        return text or ""

    reverse = token_map.reverse_map

    def _replace(m: re.Match) -> str:
        label = m.group(1)  # e.g. "PERSON_1"
        return reverse.get(label, m.group(0))  # fallback to token if unknown

    return _TOKEN_RE.sub(_replace, text)


# -----------------------------------------------------------------------
# Streaming detokenization
# -----------------------------------------------------------------------


def detokenize_stream(
    chunk: str,
    token_map: "TokenMap",
    buffer: str = "",
) -> tuple[str, str]:
    """Detokenize a single streaming chunk, returning flushed output and
    any remaining buffer.

    Parameters
    ----------
    chunk:
        The new text fragment received from the LLM.
    token_map:
        The token map from request tokenization.
    buffer:
        Leftover text from the previous call that might contain an
        incomplete token (e.g. ``"[PERS"``).

    Returns
    -------
    (output, new_buffer)
        *output* is safe to send to the client.
        *new_buffer* should be passed to the next call.
    """
    if token_map.size == 0:
        # No tokens to replace — fast path.
        return (buffer + chunk, "")

    combined = buffer + chunk

    if not combined:
        return ("", "")

    # Find the last '[' that might be the start of an incomplete token.
    last_bracket = combined.rfind("[")

    if last_bracket == -1:
        # No brackets at all — everything is safe to emit.
        return (_apply_detokenize(combined, token_map), "")

    # Check if the bracket is part of a *complete* token.
    tail = combined[last_bracket:]
    if _TOKEN_RE.match(tail):
        # The last bracket-started sequence is a complete token.
        # But there might still be a trailing '[' after the matched token...
        # Detokenize the entire string and check the very end.
        detokenized = _apply_detokenize(combined, token_map)
        # Check if the detokenized text ends with an incomplete bracket.
        final_bracket = detokenized.rfind("[")
        if final_bracket >= 0 and not _TOKEN_RE.match(detokenized[final_bracket:]):
            # Tail is an incomplete token reference — buffer it.
            return (detokenized[:final_bracket], detokenized[final_bracket:])
        return (detokenized, "")

    # The bracket at last_bracket starts an *incomplete* sequence.
    # Only buffer it if it looks like it could plausibly become a token.
    if len(tail) < _MAX_TOKEN_LEN and _could_be_token_prefix(tail):
        safe_part = combined[:last_bracket]
        return (_apply_detokenize(safe_part, token_map), tail)

    # The bracket doesn't look like a token prefix — emit everything.
    return (_apply_detokenize(combined, token_map), "")


def flush_buffer(buffer: str, token_map: "TokenMap") -> str:
    """Flush any remaining buffer at end-of-stream.

    Called when the SSE stream is complete to emit any buffered text
    that was being held for potential token completion.
    """
    if not buffer:
        return ""
    return _apply_detokenize(buffer, token_map)


# -----------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------

def _apply_detokenize(text: str, token_map: "TokenMap") -> str:
    """Apply token replacement using the reverse map."""
    reverse = token_map.reverse_map

    def _replace(m: re.Match) -> str:
        label = m.group(1)
        return reverse.get(label, m.group(0))

    return _TOKEN_RE.sub(_replace, text)


def _could_be_token_prefix(s: str) -> bool:
    """Return True if *s* looks like the beginning of a ``[TYPE_N]`` token.

    Examples of valid prefixes: ``[``, ``[P``, ``[PERSON``, ``[PERSON_``,
    ``[PERSON_1``.
    """
    if not s or s[0] != "[":
        return False

    # After the '[', we expect uppercase letters, digits, or underscores.
    body = s[1:]
    if not body:
        return True  # just "[" — could be start of a token

    return bool(re.match(r"^[A-Z0-9_]+$", body))
