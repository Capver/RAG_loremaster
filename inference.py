"""Embedding generation and LLM streaming for local (Ollama) and cloud (Gemini) backends."""

import os
import sys
import json
import requests
from google import genai
from google.genai import types

# Module-level singleton (initialised lazily on first cloud call)
_gemini_client = None

OLLAMA_BASE_URL = "http://localhost:11434"
LOCAL_EMBED_MODEL = "bge-large"
LOCAL_LLM_MODEL = "gemma4:12b"
CLOUD_EMBED_MODEL = "gemini-embedding-001"
CLOUD_LLM_MODEL = "gemini-3.1-flash-lite"
EMBED_DIMENSIONS = 768


def get_gemini_client() -> genai.Client:
    """Return the singleton Gemini API client, creating it on first call.

    Reads the API key from GEMINI_API_KEY or API_KEY environment variables.
    Returns None if neither variable is set.
    """
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY")
        if api_key:
            _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def get_embedding(text_input: str, mode: str) -> list:
    """Generate an embedding vector for a single text string.

    Args:
        text_input: The text to embed.
        mode: Either "local" (Ollama) or "cloud" (Gemini API).

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        ValueError: If mode is not "local" or "cloud", or if the cloud
            client is not initialised.
    """
    if mode == "local":
        payload = {"model": LOCAL_EMBED_MODEL, "input": text_input}
        res = requests.post(f"{OLLAMA_BASE_URL}/api/embed", json=payload).json()
        return res["embeddings"][0]

    if mode == "cloud":
        client = get_gemini_client()
        if client is None:
            raise ValueError("Gemini client not initialised. Set GEMINI_API_KEY or API_KEY.")
        result = client.models.embed_content(
            model=CLOUD_EMBED_MODEL,
            contents=text_input,
            config=types.EmbedContentConfig(output_dimensionality=EMBED_DIMENSIONS),
        )
        return result.embeddings[0].values

    raise ValueError(f"Unsupported execution mode: {mode}")


def get_embeddings_batch(texts: list, mode: str) -> list:
    """Generate embeddings for multiple texts in a single API call.

    Falls back to an empty list on failure so the caller can retry
    individually via get_embedding().

    Args:
        texts: List of strings to embed.
        mode: Either "local" (Ollama) or "cloud" (Gemini API).

    Returns:
        A list of embedding vectors (each a list of floats), or an empty
        list if the batch call fails.
    """
    if not texts:
        return []

    if mode == "local":
        try:
            payload = {"model": LOCAL_EMBED_MODEL, "input": texts}
            res = requests.post(f"{OLLAMA_BASE_URL}/api/embed", json=payload).json()
            return res.get("embeddings", [])
        except Exception as e:
            print(f"\n⚠️ Local batch embedding failed: {e}")
            return []

    if mode == "cloud":
        client = get_gemini_client()
        if client is None:
            print("\n⚠️ Cloud batch embedding failed: Gemini client not initialised.")
            return []
        try:
            result = client.models.embed_content(
                model=CLOUD_EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=EMBED_DIMENSIONS),
            )
            return [emb.values for emb in result.embeddings]
        except Exception as e:
            print(f"\n⚠️ Cloud batch embedding failed: {e}")
            return []

    raise ValueError(f"Unsupported execution mode: {mode}")


def stream_llm_response(prompt: str, mode: str) -> None:
    """Stream an LLM completion to stdout token-by-token.

    Args:
        prompt: The full prompt (including injected context) to send.
        mode: Either "local" (Ollama) or "cloud" (Gemini API).
    """
    if mode == "local":
        payload = {
            "model": LOCAL_LLM_MODEL,
            "prompt": prompt,
            "stream": True,
            "options": {"num_ctx": 16384},
        }
        response = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, stream=True)
        for line in response.iter_lines():
            if line:
                token = json.loads(line.decode("utf-8"))
                sys.stdout.write(token.get("response", ""))
                sys.stdout.flush()

    elif mode == "cloud":
        client = get_gemini_client()
        if client is None:
            raise ValueError("Gemini client not initialised. Set GEMINI_API_KEY or API_KEY.")
        response = client.models.generate_content_stream(
            model=CLOUD_LLM_MODEL,
            contents=prompt,
        )
        for chunk in response:
            sys.stdout.write(chunk.text)
            sys.stdout.flush()

    else:
        raise ValueError(f"Unsupported execution mode: {mode}")
