"""Tests for the auth middleware module."""

from __future__ import annotations

import hashlib

import pytest
from fastapi import HTTPException

from src.middleware.auth import hash_api_key, verify_api_key, _hash_sha256, get_current_api_key


# -----------------------------------------------------------------------
# hash_api_key (now uses bcrypt)
# -----------------------------------------------------------------------

class TestHashApiKey:
    def test_bcrypt_format(self) -> None:
        """hash_api_key should produce a bcrypt hash starting with $2b$."""
        key = "ag_test_1234567890abcdef"
        result = hash_api_key(key)
        assert result.startswith("$2b$")

    def test_different_keys_produce_different_hashes(self) -> None:
        h1 = hash_api_key("key-alpha")
        h2 = hash_api_key("key-beta")
        assert h1 != h2

    def test_bcrypt_hash_length(self) -> None:
        """bcrypt hash is always 60 characters."""
        result = hash_api_key("anything")
        assert len(result) == 60

    def test_verify_bcrypt_hash(self) -> None:
        """verify_api_key should validate against a bcrypt hash."""
        key = "my-secret-key"
        hashed = hash_api_key(key)
        assert verify_api_key(key, hashed) is True
        assert verify_api_key("wrong-key", hashed) is False

    def test_verify_sha256_fallback(self) -> None:
        """verify_api_key should also accept legacy SHA-256 hashes."""
        key = "legacy-key"
        sha_hash = _hash_sha256(key)
        assert verify_api_key(key, sha_hash) is True
        assert verify_api_key("wrong-key", sha_hash) is False

    def test_sha256_legacy_function(self) -> None:
        """_hash_sha256 should produce standard SHA-256 hex digest."""
        key = "test-key"
        expected = hashlib.sha256(key.encode("utf-8")).hexdigest()
        assert _hash_sha256(key) == expected
        assert len(_hash_sha256(key)) == 64


# -----------------------------------------------------------------------
# Missing API key
# -----------------------------------------------------------------------

class TestMissingApiKey:
    @pytest.mark.asyncio
    async def test_missing_api_key_raises_401(self) -> None:
        """Calling get_current_api_key with no key should raise 401."""
        from unittest.mock import AsyncMock

        mock_session = AsyncMock()

        with pytest.raises(HTTPException) as exc_info:
            await get_current_api_key(
                x_api_key=None,
                authorization=None,
                session=mock_session,
            )
        assert exc_info.value.status_code == 401
        assert "Missing API key" in exc_info.value.detail
