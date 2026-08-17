import json
import os

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4-flash"


class OpenRouterError(Exception):
    pass


async def call_json_agent(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict:
    api_key = os.environ["OPENROUTER_API_KEY"].strip()
    if api_key.lower().startswith("bearer "):
        api_key = api_key[7:].strip()
    payload = {
        "model": MODEL,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
    if resp.status_code != 200:
        raise OpenRouterError(f"OpenRouter request failed ({resp.status_code}): {resp.text[:500]}")
    data = resp.json()
    try:
        raw = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise OpenRouterError(f"Unexpected OpenRouter response shape: {data}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OpenRouterError(f"Model did not return valid JSON: {raw[:500]}") from exc
