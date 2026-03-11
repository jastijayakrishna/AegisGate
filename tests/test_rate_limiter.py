"""Tests for the RateLimiter middleware component."""

from __future__ import annotations

import pytest
import pytest_asyncio
from fastapi import HTTPException

from src.middleware.rate_limiter import RateLimiter


@pytest.fixture
def limiter() -> RateLimiter:
    """Return a rate limiter allowing 5 requests per minute."""
    return RateLimiter(requests_per_minute=5, tokens_per_minute=10000, enabled=True)


@pytest.fixture
def disabled_limiter() -> RateLimiter:
    """Return a disabled rate limiter."""
    return RateLimiter(requests_per_minute=1, tokens_per_minute=1, enabled=False)


# -----------------------------------------------------------------------
# Requests within limit
# -----------------------------------------------------------------------

class TestWithinLimit:
    @pytest.mark.asyncio
    async def test_requests_within_limit_allowed(self, limiter: RateLimiter) -> None:
        """Requests within the configured limit should not raise."""
        for _ in range(5):
            await limiter.check_request_limit("user-1")

    @pytest.mark.asyncio
    async def test_single_request_passes(self, limiter: RateLimiter) -> None:
        await limiter.check_request_limit("user-2")


# -----------------------------------------------------------------------
# Requests over limit
# -----------------------------------------------------------------------

class TestOverLimit:
    @pytest.mark.asyncio
    async def test_over_limit_raises_429(self, limiter: RateLimiter) -> None:
        """Exceeding the request limit should raise HTTPException 429."""
        for _ in range(5):
            await limiter.check_request_limit("user-3")

        with pytest.raises(HTTPException) as exc_info:
            await limiter.check_request_limit("user-3")
        assert exc_info.value.status_code == 429
        assert "Rate limit" in exc_info.value.detail


# -----------------------------------------------------------------------
# Disabled limiter
# -----------------------------------------------------------------------

class TestDisabledLimiter:
    @pytest.mark.asyncio
    async def test_disabled_limiter_always_passes(
        self, disabled_limiter: RateLimiter
    ) -> None:
        """A disabled limiter should never raise, even with many requests."""
        for _ in range(100):
            await disabled_limiter.check_request_limit("user-4")


# -----------------------------------------------------------------------
# Separate buckets per key
# -----------------------------------------------------------------------

class TestSeparateBuckets:
    @pytest.mark.asyncio
    async def test_different_keys_separate_buckets(self, limiter: RateLimiter) -> None:
        """Different keys should have independent rate-limit buckets."""
        # Exhaust the limit for key-a
        for _ in range(5):
            await limiter.check_request_limit("key-a")

        # key-b should still be allowed
        await limiter.check_request_limit("key-b")

        # key-a should now be blocked
        with pytest.raises(HTTPException) as exc_info:
            await limiter.check_request_limit("key-a")
        assert exc_info.value.status_code == 429
