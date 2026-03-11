"""Tests for PII-aware response cache."""

from __future__ import annotations

import time

from src.pipeline.pii_cache import PIIAwareCache


class TestPIIAwareCache:
    """Test cache key generation, get/put, LRU eviction, and TTL."""

    def _make_cache(self, **kwargs) -> PIIAwareCache:
        return PIIAwareCache(max_size=10, ttl_seconds=60, enabled=True, **kwargs)

    # --- Normalize prompt ---

    def test_normalize_replaces_pii_with_placeholders(self) -> None:
        cache = self._make_cache()
        entities = [
            {"entity_type": "PERSON", "start": 8, "end": 18},
            {"entity_type": "US_SSN", "start": 24, "end": 35},
        ]
        text = "Patient John Smith, SSN 123-45-6789, has diabetes."
        result = cache.normalize_prompt(text, entities)

        assert "John Smith" not in result
        assert "123-45-6789" not in result
        assert "[PERSON]" in result
        assert "[US_SSN]" in result
        assert "diabetes" in result

    def test_normalize_no_entities_returns_original(self) -> None:
        cache = self._make_cache()
        text = "What is the capital of France?"
        assert cache.normalize_prompt(text, []) == text

    # --- Cache key ---

    def test_same_normalized_text_produces_same_key(self) -> None:
        cache = self._make_cache()
        key1 = cache.cache_key("Patient [PERSON], SSN [US_SSN], has diabetes.")
        key2 = cache.cache_key("Patient [PERSON], SSN [US_SSN], has diabetes.")
        assert key1 == key2

    def test_different_text_produces_different_key(self) -> None:
        cache = self._make_cache()
        key1 = cache.cache_key("Summarize treatment for [PERSON]")
        key2 = cache.cache_key("Translate treatment for [PERSON]")
        assert key1 != key2

    # --- Get / Put ---

    def test_put_and_get(self) -> None:
        cache = self._make_cache()
        cache.put("key1", "response text", mode="strip")
        entry = cache.get("key1")
        assert entry is not None
        assert entry.response_text == "response text"
        assert entry.mode == "strip"

    def test_get_miss_returns_none(self) -> None:
        cache = self._make_cache()
        assert cache.get("nonexistent") is None

    def test_get_increments_hits(self) -> None:
        cache = self._make_cache()
        cache.put("key1", "response")
        cache.get("key1")
        cache.get("key1")
        entry = cache.get("key1")
        assert entry is not None
        assert entry.hits == 3

    # --- TTL expiry ---

    def test_expired_entry_returns_none(self) -> None:
        cache = PIIAwareCache(max_size=10, ttl_seconds=0.01, enabled=True)
        cache.put("key1", "response")
        time.sleep(0.02)
        assert cache.get("key1") is None

    # --- LRU eviction ---

    def test_lru_eviction_on_capacity(self) -> None:
        cache = PIIAwareCache(max_size=3, ttl_seconds=60, enabled=True)
        cache.put("a", "resp_a")
        cache.put("b", "resp_b")
        cache.put("c", "resp_c")
        cache.put("d", "resp_d")  # Should evict "a"
        assert cache.get("a") is None
        assert cache.get("b") is not None

    def test_lru_access_prevents_eviction(self) -> None:
        cache = PIIAwareCache(max_size=3, ttl_seconds=60, enabled=True)
        cache.put("a", "resp_a")
        cache.put("b", "resp_b")
        cache.put("c", "resp_c")
        cache.get("a")  # Touch "a" to make it recently used
        cache.put("d", "resp_d")  # Should evict "b" (oldest untouched)
        assert cache.get("a") is not None
        assert cache.get("b") is None

    # --- Resubstitution ---

    def test_resubstitute_replaces_cached_fakes(self) -> None:
        cache = self._make_cache()
        cached_response = "Dear Robert Johnson, your role at DataSys is confirmed."
        cached_fakes = {"Robert Johnson": "PERSON", "DataSys": "COMPANY"}
        new_fakes = {"PERSON": "Jane Doe", "COMPANY": "MegaCorp"}

        result = cache.resubstitute(cached_response, cached_fakes, new_fakes)
        assert "Jane Doe" in result
        assert "MegaCorp" in result
        assert "Robert Johnson" not in result
        assert "DataSys" not in result

    def test_resubstitute_handles_missing_fakes(self) -> None:
        cache = self._make_cache()
        cached_response = "Dear Robert Johnson at DataSys."
        cached_fakes = {"Robert Johnson": "PERSON", "DataSys": "COMPANY"}
        new_fakes = {"PERSON": "Jane Doe"}  # No COMPANY mapping

        result = cache.resubstitute(cached_response, cached_fakes, new_fakes)
        assert "Jane Doe" in result
        assert "DataSys" in result  # Unchanged — no mapping provided

    # --- Disabled cache ---

    def test_disabled_cache_always_misses(self) -> None:
        cache = PIIAwareCache(enabled=False)
        cache.put("key1", "response")
        assert cache.get("key1") is None

    # --- Stats ---

    def test_stats_tracking(self) -> None:
        cache = self._make_cache()
        cache.put("key1", "response")
        cache.get("key1")  # hit
        cache.get("key2")  # miss

        stats = cache.stats
        assert stats.total_hits == 1
        assert stats.total_misses == 1
        assert stats.current_size == 1
        assert stats.hit_rate == 0.5

    # --- Clear and purge ---

    def test_clear_empties_cache(self) -> None:
        cache = self._make_cache()
        cache.put("a", "1")
        cache.put("b", "2")
        cache.clear()
        assert cache.get("a") is None
        assert cache.get("b") is None

    def test_purge_expired(self) -> None:
        cache = PIIAwareCache(max_size=10, ttl_seconds=0.01, enabled=True)
        cache.put("a", "1")
        cache.put("b", "2")
        time.sleep(0.02)
        purged = cache.purge_expired()
        assert purged == 2

    # --- End-to-end scenario ---

    def test_e2e_strip_cache_scenario(self) -> None:
        """Two users ask same question with different names -> cache hit."""
        cache = self._make_cache()

        # User A: "Summarize treatment for John Smith, SSN 123-45-6789"
        entities_a = [
            {"entity_type": "PERSON", "start": 24, "end": 34},
            {"entity_type": "US_SSN", "start": 40, "end": 51},
        ]
        text_a = "Summarize treatment for John Smith, SSN 123-45-6789."
        norm_a = cache.normalize_prompt(text_a, entities_a)
        key_a = cache.cache_key(norm_a)

        # Store response for User A
        cache.put(key_a, "Treatment options include diet and exercise.", mode="strip")

        # User B: "Summarize treatment for Jane Doe, SSN 987-65-4321"
        entities_b = [
            {"entity_type": "PERSON", "start": 24, "end": 32},
            {"entity_type": "US_SSN", "start": 38, "end": 49},
        ]
        text_b = "Summarize treatment for Jane Doe, SSN 987-65-4321."
        norm_b = cache.normalize_prompt(text_b, entities_b)
        key_b = cache.cache_key(norm_b)

        # Same normalized form -> same cache key
        assert key_a == key_b

        # Cache hit!
        entry = cache.get(key_b)
        assert entry is not None
        assert entry.response_text == "Treatment options include diet and exercise."

    def test_e2e_mask_cache_scenario(self) -> None:
        """Mask mode: cache hit with fake value resubstitution."""
        cache = self._make_cache()

        # User A's masked response
        cached_response = "Dear Robert Johnson, your role at DataSys is confirmed."
        cached_fakes = {"Robert Johnson": "PERSON", "DataSys": "COMPANY"}
        key = "mask_key_1"
        cache.put(key, cached_response, mode="mask", fake_to_type=cached_fakes)

        # User B's fakes
        new_fakes = {"PERSON": "Emily Watson", "COMPANY": "TechGlobal"}

        entry = cache.get(key)
        assert entry is not None
        result = cache.resubstitute(entry.response_text, entry.fake_to_type, new_fakes)

        assert "Emily Watson" in result
        assert "TechGlobal" in result
        assert "Robert Johnson" not in result
