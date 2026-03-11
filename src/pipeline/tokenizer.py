"""Deterministic PII tokenization for AegisGate.

Replaces detected PII entities with deterministic, semantically-coherent
tokens before the prompt is forwarded to an LLM provider.

Key properties
--------------
* **Deterministic reuse** — The *same* entity value always maps to the same
  token within a request (``"John Smith" → [PERSON_1]`` everywhere).
* **Scope isolation** — Each :class:`TokenMap` is bound to a ``request_id``.
  Token namespaces never leak across requests.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("aegisgate.tokenizer")

# Matches tokens we produce, e.g. [PERSON_1] or [EMAIL_ADDRESS_3].
TOKEN_PATTERN = re.compile(r"\[([A-Z][A-Z0-9_]*_\d+)\]")


@dataclass
class TokenMap:
    """Per-request mapping between entity values and their tokens.

    Parameters
    ----------
    request_id:
        UUID of the request this map belongs to.  Used solely as a label
        for logging/debugging — isolation comes from the fact that each
        request creates its own ``TokenMap`` instance.
    """

    request_id: str
    # entity_type → {original_value → token_label}
    _forward: dict[str, dict[str, str]] = field(default_factory=dict)
    # token_label (without brackets) → original_value
    _reverse: dict[str, str] = field(default_factory=dict)
    # entity_type → next counter
    _counters: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def get_or_create(self, entity_type: str, entity_value: str) -> str:
        """Return the token for *entity_value*, creating one if needed.

        If the same ``(entity_type, entity_value)`` pair has been seen
        before in this request, the *same* token is returned — this is
        what makes tokenization **deterministic**.
        """
        type_map = self._forward.setdefault(entity_type, {})

        existing = type_map.get(entity_value)
        if existing is not None:
            return existing

        # Allocate a new counter for this entity type.
        count = self._counters.get(entity_type, 0) + 1
        self._counters[entity_type] = count

        token_label = f"{entity_type}_{count}"      # e.g. PERSON_1
        token_str = f"[{token_label}]"               # e.g. [PERSON_1]

        type_map[entity_value] = token_str
        self._reverse[token_label] = entity_value
        return token_str

    @property
    def reverse_map(self) -> dict[str, str]:
        """Return ``{token_label → original_value}`` for detokenization."""
        return dict(self._reverse)

    @property
    def size(self) -> int:
        return len(self._reverse)

    def __repr__(self) -> str:  # pragma: no cover
        return f"TokenMap(request_id={self.request_id!r}, entries={self.size})"


# -----------------------------------------------------------------------
# Tokenize
# -----------------------------------------------------------------------


def tokenize(
    text: str,
    entities: list[dict],
    request_id: str,
    token_map: TokenMap | None = None,
) -> tuple[str, TokenMap]:
    """Replace PII entities in *text* with deterministic tokens.

    Parameters
    ----------
    text:
        The original prompt text.
    entities:
        List of entity dicts, each containing at minimum:
        ``entity_type``, ``start``, ``end``.  If ``redacted_text`` is
        present it is used as the entity value, otherwise we extract
        from *text* using ``start``/``end``.
    request_id:
        UUID for scope isolation.
    token_map:
        Optional pre-existing map to continue within.  If ``None`` a
        fresh one is created.

    Returns
    -------
    (tokenized_text, token_map)
    """
    if not text or not entities:
        tm = token_map or TokenMap(request_id=request_id)
        return (text or "", tm)

    tm = token_map or TokenMap(request_id=request_id)

    # Sort entities by start position so we can process left-to-right.
    sorted_ents = sorted(entities, key=lambda e: e["start"])

    # Build replacement list: [(start, end, token_str), ...]
    replacements: list[tuple[int, int, str]] = []

    for ent in sorted_ents:
        start = ent["start"]
        end = ent["end"]
        entity_type = ent["entity_type"]
        # Use the original text slice as the entity value.
        entity_value = ent.get("redacted_text") or text[start:end]

        token_str = tm.get_or_create(entity_type, entity_value)
        replacements.append((start, end, token_str))

    # Apply replacements in reverse order so earlier offsets stay valid.
    result = text
    for start, end, token_str in reversed(replacements):
        result = result[:start] + token_str + result[end:]

    logger.debug(
        "Tokenized %d entities for request %s (map size=%d)",
        len(replacements),
        request_id,
        tm.size,
    )

    return (result, tm)
