from __future__ import annotations

import os


def model_client(cfg, role: str):
    endpoint = (cfg.endpoints or {}).get(role) or {}
    if role == "judge" and not endpoint.get("base_url"):
        endpoint = (cfg.endpoints or {}).get("generation") or {}
    if not endpoint.get("base_url") or not endpoint.get("model"):
        return None, None
    import openai

    api_key = os.environ.get(endpoint.get("api_key_env") or "OPENAI_API_KEY", "EMPTY")
    client = openai.OpenAI(base_url=endpoint["base_url"], api_key=api_key,
                           timeout=20.0, max_retries=0)
    return client, endpoint["model"]
