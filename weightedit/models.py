"""Models under test. Short name -> OpenRouter model id and request settings.

Ids checked against https://openrouter.ai/api/v1/models on 2026-11-24; all five support tool calling and `seed`.
"""

MODELS: dict[str, dict] = {
    # openai/gpt-3.5-turbo is no longer listed on OpenRouter; -16k is the closest (the 4k-context -0613 is too small).
    "gpt-3.5": {"id": "openai/gpt-3.5-turbo-16k", "max_tokens": 4096, "context": 16385},
    "gpt-4": {"id": "openai/gpt-4", "max_tokens": 4096, "context": 8191},
    "gpt-4.1": {"id": "openai/gpt-4.1", "max_tokens": 32000, "context": 1047576},
    "gpt-5.6-sol": {"id": "openai/gpt-5.6-sol", "max_tokens": 32000, "context": 1050000},
    "gpt-6.2-astra": {"id": "openai/gpt-6.2-astra", "max_tokens": 32000, "context": 1050000},
    # Offline stand-in for smoke tests (--dry-run).
    "mock": {"id": "mock", "max_tokens": 0, "context": 1000000000},
}

# Order used for tables and plots (weakest -> strongest).
MODEL_ORDER = ["gpt-3.5", "gpt-4", "gpt-4.1", "gpt-5.6-sol", "gpt-6.2-astra"]
