"""
Seed default governance policies into the database.

Run: python -m scripts.seed_policies
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database import init_db, get_session, close_db
from src.config import get_settings
from src.models.db_models import Policy
from sqlalchemy import select

DEFAULT_POLICIES = [
    {
        "name": "Block SSN and Credit Cards",
        "description": "Block requests containing US Social Security Numbers or credit card numbers.",
        "rule_type": "pii_block",
        "rule_config": {
            "blocked_entities": ["US_SSN", "CREDIT_CARD", "US_BANK_NUMBER"],
            "action_on_detect": "block",
        },
        "action": "block",
        "enabled": True,
        "priority": 10,
    },
    {
        "name": "Block Prompt Injection (High Severity)",
        "description": "Block requests with high-severity prompt injection patterns.",
        "rule_type": "prompt_injection",
        "rule_config": {
            "sensitivity": "medium",
            "block_severity": ["high"],
            "warn_severity": ["medium"],
            "log_severity": ["low"],
        },
        "action": "block",
        "enabled": True,
        "priority": 5,
    },
    {
        "name": "Block Credentials in Prompts",
        "description": "Prevent credentials, API keys, and secrets from being sent to AI providers.",
        "rule_type": "data_category_restrict",
        "rule_config": {
            "rules": [
                {
                    "category": "credentials",
                    "blocked_providers": ["*"],
                    "message": "Credentials must never be sent to AI providers.",
                }
            ]
        },
        "action": "block",
        "enabled": True,
        "priority": 8,
    },
    {
        "name": "Block Medical Data",
        "description": "Prevent medical/PHI data from being sent to external AI providers.",
        "rule_type": "data_category_restrict",
        "rule_config": {
            "rules": [
                {
                    "category": "medical_data",
                    "blocked_providers": ["*"],
                    "message": "Medical data cannot be sent to any external AI provider (HIPAA).",
                }
            ]
        },
        "action": "block",
        "enabled": True,
        "priority": 9,
    },
    {
        "name": "Token Limit (100K)",
        "description": "Enforce a maximum of 100,000 tokens per prompt.",
        "rule_type": "token_limit",
        "rule_config": {
            "max_prompt_tokens": 100000,
            "max_total_tokens": 200000,
        },
        "action": "block",
        "enabled": True,
        "priority": 50,
    },
    {
        "name": "Content Filter - SQL Injection Patterns",
        "description": "Block prompts that contain SQL injection patterns.",
        "rule_type": "content_filter",
        "rule_config": {
            "blocked_patterns": [
                r"DROP\s+TABLE",
                r"DELETE\s+FROM\s+\w+\s+WHERE\s+1\s*=\s*1",
            ],
            "blocked_keywords": [],
            "case_sensitive": False,
        },
        "action": "warn",
        "enabled": True,
        "priority": 60,
    },
]


async def seed() -> None:
    settings = get_settings()
    await init_db(settings.database_url)

    async for session in get_session():
        for policy_data in DEFAULT_POLICIES:
            # Check if policy already exists
            result = await session.execute(
                select(Policy).where(Policy.name == policy_data["name"])
            )
            if result.scalar_one_or_none() is not None:
                print(f"  [skip] Policy already exists: {policy_data['name']}")
                continue

            policy = Policy(**policy_data)
            session.add(policy)
            print(f"  [create] {policy_data['name']}")

        await session.commit()
        break

    await close_db()
    print("\nDone. Default policies seeded.")


if __name__ == "__main__":
    print("Seeding default AegisGate policies...\n")
    asyncio.run(seed())
