"""
Thin wrapper around free-tier LLM APIs.

Groq, Google's Gemini, and Cerebras all offer OpenAI-compatible endpoints,
so we can use the same `openai` Python package for any of them -- just
swap the base_url and model name. This keeps the model choice in ONE
place, so if a provider deprecates a model, you fix it here instead of
hunting through every file that calls the LLM.

Free-tier catalogs change over time, sometimes within weeks (Cerebras in
particular has been observed to prune its model list without much
warning). If you get a "model not found" / 404 error, don't guess from
docs -- call list_available_models() below to see exactly what YOUR
account can currently access, then update default_model here.

The pipeline makes several sequential LLM calls per run (theme extraction
per company, the comparison pass, one same-side check per candidate
match), which can trip a free tier's per-minute/queue limits even when
you're nowhere near the daily cap. chat() automatically retries on a
transient rate-limit error with a short backoff before giving up.
"""

import os
import time
from openai import OpenAI, RateLimitError

PROVIDER_CONFIG = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "default_model": "gpt-oss-120b",
    },
}


def list_available_models() -> list[str]:
    """
    Queries the configured provider directly for the model IDs your
    account can actually access right now. More reliable than any
    documentation, since free-tier catalogs can change without notice.
    """
    client, _ = get_client()
    models = client.models.list()
    return [m.id for m in models.data]


def get_client() -> tuple[OpenAI, str]:
    """
    Builds an OpenAI-compatible client based on LLM_PROVIDER / LLM_API_KEY
    in your .env file. Returns (client, model_name).
    """
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    api_key = os.getenv("LLM_API_KEY")

    if not api_key or api_key == "your-key-here":
        raise ValueError(
            "LLM_API_KEY is not set. Copy .env.example to .env and add "
            "your free API key from console.groq.com or aistudio.google.com."
        )

    if provider not in PROVIDER_CONFIG:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'groq', 'gemini', or 'cerebras'.")

    config = PROVIDER_CONFIG[provider]
    client = OpenAI(api_key=api_key, base_url=config["base_url"])
    model = os.getenv("LLM_MODEL", config["default_model"])

    return client, model


def chat(prompt: str, system: str = "", temperature: float = 0.2,
         max_retries: int = 4, initial_backoff: float = 5.0) -> str:
    """
    Sends a single prompt to the configured LLM and returns the text response.
    Kept deliberately simple -- no streaming, no multi-turn history -- since
    every call in this project is a one-shot summarize/compare task.

    Automatically retries with exponential backoff if the provider returns
    a transient rate-limit error (queue congestion, per-minute cap) -- this
    is common on free tiers under bursty usage and usually clears within
    seconds, so it's worth waiting rather than failing the whole pipeline.
    """
    client, model = get_client()

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    backoff = initial_backoff
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except RateLimitError as e:
            last_error = e
            if attempt < max_retries:
                print(f"  Rate limited, retrying in {backoff:.0f}s "
                      f"(attempt {attempt + 1}/{max_retries})...")
                time.sleep(backoff)
                backoff *= 2  # exponential backoff
            else:
                print(f"  Still rate limited after {max_retries} retries. "
                      f"This may be the DAILY cap rather than a transient "
                      f"queue limit -- check your provider's dashboard.")

    raise last_error


if __name__ == "__main__":
    # Quick manual test: python src/llm_client.py
    from dotenv import load_dotenv
    load_dotenv()

    reply = chat("Reply with exactly the word: working")
    print(f"LLM response: {reply}")
