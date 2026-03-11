"""
Token-bucket rate limiter.

Provides per-key and global rate limiting for both request count
and token consumption. Runs entirely in-memory for speed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, Request

logger = logging.getLogger("aegisgate.rate_limiter")


@dataclass
class _Bucket:
    """A single token bucket."""
    capacity: float
    tokens: float
    refill_rate: float  # tokens per second
    last_refill: float = field(default_factory=time.monotonic)

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def try_consume(self, amount: float = 1.0) -> bool:
        self._refill()
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False

    @property
    def retry_after(self) -> float:
        """Seconds until the next token is available."""
        self._refill()
        if self.tokens >= 1.0:
            return 0.0
        deficit = 1.0 - self.tokens
        return deficit / self.refill_rate


class RateLimiter:
    """
    In-memory rate limiter using per-key token buckets.

    Two buckets per key:
      - request bucket (requests per minute)
      - token bucket (AI tokens per minute)
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        tokens_per_minute: int = 100_000,
        enabled: bool = True,
    ) -> None:
        self._enabled = enabled
        self._default_rpm = requests_per_minute
        self._default_tpm = tokens_per_minute
        self._request_buckets: dict[str, _Bucket] = {}
        self._token_buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()
        self._cleanup_counter = 0

    def _get_request_bucket(self, key: str, override_rpm: int | None = None) -> _Bucket:
        if key not in self._request_buckets:
            rpm = override_rpm or self._default_rpm
            self._request_buckets[key] = _Bucket(
                capacity=float(rpm),
                tokens=float(rpm),
                refill_rate=rpm / 60.0,
            )
        return self._request_buckets[key]

    def _get_token_bucket(self, key: str) -> _Bucket:
        if key not in self._token_buckets:
            self._token_buckets[key] = _Bucket(
                capacity=float(self._default_tpm),
                tokens=float(self._default_tpm),
                refill_rate=self._default_tpm / 60.0,
            )
        return self._token_buckets[key]

    async def check_request_limit(
        self,
        key: str,
        override_rpm: int | None = None,
    ) -> None:
        """
        Check if a request is allowed under the request-rate limit.
        Raises HTTPException 429 if not.
        """
        if not self._enabled:
            return

        async with self._lock:
            bucket = self._get_request_bucket(key, override_rpm)
            if not bucket.try_consume(1.0):
                retry_after = bucket.retry_after
                logger.warning("Rate limit hit for key=%s, retry_after=%.1fs", key[:12], retry_after)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_after:.1f} seconds.",
                    headers={"Retry-After": str(int(retry_after) + 1)},
                )

            # Periodic cleanup of stale buckets (every 1000 requests)
            self._cleanup_counter += 1
            if self._cleanup_counter >= 1000:
                self._cleanup_counter = 0
                await self._cleanup_stale_buckets()

    async def check_token_limit(self, key: str, token_count: int) -> None:
        """
        Check if a token consumption is allowed under the token-rate limit.
        Raises HTTPException 429 if not.
        """
        if not self._enabled:
            return

        async with self._lock:
            bucket = self._get_token_bucket(key)
            if not bucket.try_consume(float(token_count)):
                retry_after = bucket.retry_after
                logger.warning("Token rate limit hit for key=%s, tokens=%d", key[:12], token_count)
                raise HTTPException(
                    status_code=429,
                    detail=f"Token rate limit exceeded. Retry after {retry_after:.1f} seconds.",
                    headers={"Retry-After": str(int(retry_after) + 1)},
                )

    async def _cleanup_stale_buckets(self) -> None:
        """Remove buckets that haven't been used in over 10 minutes."""
        now = time.monotonic()
        stale_threshold = 600.0  # 10 minutes
        stale_keys = [
            k for k, b in self._request_buckets.items()
            if (now - b.last_refill) > stale_threshold
        ]
        for k in stale_keys:
            self._request_buckets.pop(k, None)
            self._token_buckets.pop(k, None)
        if stale_keys:
            logger.debug("Cleaned up %d stale rate-limit buckets", len(stale_keys))


async def get_rate_limit_key(request: Request) -> str:
    """
    Derive a rate-limit key from the request.
    Uses API key prefix if authenticated, otherwise client IP.
    """
    if hasattr(request.state, "api_key_prefix"):
        return f"key:{request.state.api_key_prefix}"
    client_ip = request.client.host if request.client else "unknown"
    return f"ip:{client_ip}"
