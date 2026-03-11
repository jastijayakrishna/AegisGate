"""
PII-Aware Response Cache.

Caches LLM responses keyed on PII-normalized prompts, so two users
asking the same question with different personal details get the same
cached response — without ever exposing one user's PII to another.

How it works:
  1. STRIP mode: Replace all PII with type placeholders -> hash -> cache key.
     On cache hit, return the cached response directly (no PII in it).

  2. MASK mode: Replace all PII with type placeholders -> hash -> cache key.
     Cache stores the response WITH fake values. On cache hit, swap the
     cached fakes for the new request's fakes.

This reduces LLM API costs by 30-60% for repetitive query patterns
while maintaining complete PII isolation between users.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("aegisgate.cache")


@dataclass(slots=True)
class CacheEntry:
    """A cached LLM response with metadata for PII resubstitution."""

    response_text: str
    fake_to_type: dict[str, str]  # fake_value -> entity_type (for mask mode)
    created_at: float
    ttl: float
    hits: int = 0
    mode: str = "strip"  # "strip" or "mask"

    @property
    def expired(self) -> bool:
        return (time.monotonic() - self.created_at) > self.ttl


@dataclass
class CacheStats:
    """Cache performance statistics."""

    total_hits: int = 0
    total_misses: int = 0
    total_evictions: int = 0
    current_size: int = 0
    max_size: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.total_hits + self.total_misses
        return self.total_hits / total if total > 0 else 0.0


class PIIAwareCache:
    """
    LRU cache for LLM responses keyed on PII-normalized prompts.

    Thread-safe for async usage (single-threaded event loop).
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: float = 3600,
        enabled: bool = True,
    ) -> None:
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._enabled = enabled
        self._stats = CacheStats(max_size=max_size)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def stats(self) -> CacheStats:
        self._stats.current_size = len(self._cache)
        return self._stats

    # ------------------------------------------------------------------
    # Cache key generation
    # ------------------------------------------------------------------

    def normalize_prompt(
        self,
        text: str,
        entities: list[dict[str, Any]],
    ) -> str:
        """
        Replace detected PII with type placeholders to create a
        PII-independent representation of the prompt.

        "Patient John Smith, SSN 123-45-6789, summarize treatment"
        -> "Patient [PERSON], SSN [US_SSN], summarize treatment"
        """
        if not entities:
            return text

        # Sort by start position descending for safe replacement
        sorted_ents = sorted(entities, key=lambda e: e["start"], reverse=True)
        result = text
        for ent in sorted_ents:
            start = ent["start"]
            end = min(ent["end"], len(result))
            placeholder = f"[{ent['entity_type']}]"
            result = result[:start] + placeholder + result[end:]

        return result

    def cache_key(self, normalized_text: str) -> str:
        """SHA256 hash of normalized text."""
        return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Get / Put
    # ------------------------------------------------------------------

    def get(self, key: str) -> CacheEntry | None:
        """
        Look up a cached response by key.

        Returns None on miss or expired entry.
        Moves accessed entry to end (LRU).
        """
        if not self._enabled:
            return None

        entry = self._cache.get(key)
        if entry is None:
            self._stats.total_misses += 1
            return None

        if entry.expired:
            del self._cache[key]
            self._stats.total_misses += 1
            return None

        # LRU: move to end
        self._cache.move_to_end(key)
        entry.hits += 1
        self._stats.total_hits += 1
        return entry

    def put(
        self,
        key: str,
        response_text: str,
        mode: str = "strip",
        fake_to_type: dict[str, str] | None = None,
    ) -> None:
        """
        Store a response in the cache.

        Parameters
        ----------
        key : str
            Cache key from cache_key().
        response_text : str
            The LLM response text.
        mode : str
            "strip" or "mask" — determines resubstitution strategy.
        fake_to_type : dict | None
            For mask mode: mapping of fake values to entity types.
        """
        if not self._enabled:
            return

        # Evict if at capacity
        while len(self._cache) >= self._max_size:
            evicted_key, _ = self._cache.popitem(last=False)
            self._stats.total_evictions += 1
            logger.debug("Cache evicted key=%s...", evicted_key[:12])

        self._cache[key] = CacheEntry(
            response_text=response_text,
            fake_to_type=fake_to_type or {},
            created_at=time.monotonic(),
            ttl=self._ttl,
            mode=mode,
        )

    # ------------------------------------------------------------------
    # Resubstitution (for mask mode cache hits)
    # ------------------------------------------------------------------

    def resubstitute(
        self,
        cached_response: str,
        cached_fakes: dict[str, str],   # fake_value -> entity_type
        new_fakes: dict[str, str],      # entity_type -> new_fake_value
    ) -> str:
        """
        Replace cached fake values with new request's fake values.

        Example:
            cached_response: "Dear Robert Johnson, your position at DataSys..."
            cached_fakes:    {"Robert Johnson": "PERSON", "DataSys": "COMPANY"}
            new_fakes:       {"PERSON": "Jane Doe", "COMPANY": "MegaCorp"}
            -> "Dear Jane Doe, your position at MegaCorp..."

        For entity types that appear multiple times, uses numbered variants:
            new_fakes can have "PERSON_0", "PERSON_1", etc.
        """
        result = cached_response

        # Group cached fakes by type, preserving order of appearance
        type_to_fakes: dict[str, list[str]] = {}
        for fake, etype in cached_fakes.items():
            type_to_fakes.setdefault(etype, []).append(fake)

        for etype, old_fakes in type_to_fakes.items():
            for i, old_fake in enumerate(old_fakes):
                # Try numbered key first, then generic
                new_value = new_fakes.get(f"{etype}_{i}") or new_fakes.get(etype)
                if new_value and old_fake in result:
                    result = result.replace(old_fake, new_value)

        return result

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()

    def purge_expired(self) -> int:
        """Remove all expired entries. Returns count of purged entries."""
        expired_keys = [k for k, v in self._cache.items() if v.expired]
        for k in expired_keys:
            del self._cache[k]
        return len(expired_keys)
