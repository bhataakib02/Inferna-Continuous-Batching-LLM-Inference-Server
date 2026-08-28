"""Thin Python client SDK for the Inferna inference server.

Provides both blocking and streaming interfaces per functions.md §8
and docs/API.md.
"""

from __future__ import annotations

from typing import Iterator

import httpx


class InfernaClient:
    """Client for the Inferna inference API.

    Usage:
        client = InfernaClient(base_url="http://localhost:8000", api_key="...")

        # Blocking
        text = client.generate(prompt="Hello", max_tokens=64)

        # Streaming
        for token in client.generate_stream(prompt="Hello", max_tokens=64):
            print(token, end="", flush=True)
    """

    def __init__(self, base_url: str, api_key: str, timeout: float = 300.0) -> None:
        """Initialize the client.

        Args:
            base_url: Server base URL (e.g., "http://localhost:8000").
            api_key: API key for Bearer auth.
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def generate(self, prompt: str, **kwargs) -> str:
        """Blocking call, returns full generated text.

        Args:
            prompt: The input prompt.
            **kwargs: Additional generation params (max_tokens, temperature, top_p).

        Returns:
            The generated text string.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
        """
        payload = {"prompt": prompt, "stream": False, **kwargs}

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/generate",
                json=payload,
                headers=self._headers,
            )
            response.raise_for_status()
            return response.json()["text"]

    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generator yielding tokens as they arrive via SSE.

        Args:
            prompt: The input prompt.
            **kwargs: Additional generation params (max_tokens, temperature, top_p).

        Yields:
            Individual token strings as they are generated.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
        """
        payload = {"prompt": prompt, "stream": True, **kwargs}

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/generate",
                json=payload,
                headers=self._headers,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            return
                        try:
                            import json
                            event = json.loads(data)
                            if "token" in event:
                                yield event["token"]
                            elif "error" in event:
                                raise RuntimeError(f"Server error: {event['error']}")
                        except (ValueError, KeyError):
                            continue

    def health(self) -> dict:
        """Check server health.

        Returns:
            Health status dict with status, model_loaded, uptime_s.
        """
        with httpx.Client(timeout=10.0) as client:
            response = client.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()
