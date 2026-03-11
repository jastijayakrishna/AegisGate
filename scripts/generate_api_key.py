"""
Generate a new AegisGate API key.

Run: python -m scripts.generate_api_key --name "My App" --scopes proxy,audit
"""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.database import close_db, get_session, init_db
from src.middleware.auth import hash_api_key
from src.models.db_models import ApiKey as APIKey


async def generate(
    name: str,
    scopes: list[str],
    expires_days: int | None = None,
) -> None:
    settings = get_settings()
    await init_db(settings.database_url)

    raw_key = f"ag_live_{secrets.token_urlsafe(32)}"
    key_hash = hash_api_key(raw_key)
    key_prefix = raw_key[:8]

    expires_at = None
    if expires_days:
        expires_at = datetime.now(UTC) + timedelta(days=expires_days)

    async for session in get_session():
        db_key = APIKey(
            key_hash=key_hash,
            key_prefix=key_prefix,
            name=name,
            scopes=scopes,
            is_active=True,
            expires_at=expires_at,
        )
        session.add(db_key)
        await session.commit()
        break

    await close_db()

    print("\n" + "=" * 60)
    print("  New AegisGate API Key Generated")
    print("=" * 60)
    print(f"  Key:     {raw_key}")
    print(f"  Prefix:  {key_prefix}")
    print(f"  Name:    {name}")
    print(f"  Scopes:  {', '.join(scopes)}")
    if expires_at:
        print(f"  Expires: {expires_at.isoformat()}")
    else:
        print("  Expires: Never")
    print("=" * 60)
    print("\n  Save this key — it will NOT be shown again.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an AegisGate API key")
    parser.add_argument("--name", required=True, help="Human-readable name for the key")
    parser.add_argument(
        "--scopes",
        default="proxy",
        help="Comma-separated scopes (default: proxy). Available: admin, proxy, audit, inventory",
    )
    parser.add_argument(
        "--expires-days",
        type=int,
        default=None,
        help="Number of days until expiration (default: never)",
    )
    args = parser.parse_args()

    scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    asyncio.run(generate(args.name, scopes, args.expires_days))


if __name__ == "__main__":
    main()
