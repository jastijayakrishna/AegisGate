"""
AegisGate SDK — Drop-in privacy wrapper for AI provider clients.

Usage (OpenAI):
    from aegisgate_sdk import OpenAI

    client = OpenAI()  # Uses AEGISGATE_URL and AEGISGATE_API_KEY env vars
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Usage (Anthropic):
    from aegisgate_sdk import Anthropic

    client = Anthropic()
    message = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello!"}],
    )

All API calls are transparently routed through AegisGate's privacy
pipeline. PII is detected, stripped/masked/blocked before reaching
the upstream provider. No code changes required beyond the import.
"""

from aegisgate_sdk.openai_wrapper import OpenAI, AsyncOpenAI
from aegisgate_sdk.anthropic_wrapper import Anthropic, AsyncAnthropic
from aegisgate_sdk._config import configure, get_config

__all__ = [
    "OpenAI",
    "AsyncOpenAI",
    "Anthropic",
    "AsyncAnthropic",
    "configure",
    "get_config",
]

__version__ = "0.1.0"
