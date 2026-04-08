"""
Claude client for Azure AI Foundry with disk-based caching.

Uses the Anthropic Messages API format via Azure endpoint.
Supports per-engagement (large context) analysis mode.
"""

import hashlib
import json
import os
import ssl
import time
import urllib.request
import urllib.error
from typing import Optional

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CTX = ssl.create_default_context()

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.claude_cache')

DEFAULT_ENDPOINT = os.environ.get(
    "ITHILDIN_AZURE_ENDPOINT",
    "https://your-endpoint.services.ai.azure.com/anthropic/v1/messages"
)
DEFAULT_API_KEY = os.environ.get(
    "ITHILDIN_AZURE_API_KEY",
    ""
)


class ClaudeClient:
    """Client for Claude via Azure AI Foundry with disk caching."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT,
                 api_key: str = DEFAULT_API_KEY,
                 cache_dir: str = CACHE_DIR,
                 model: str = "claude-opus-4-6",
                 max_tokens: int = 4096):
        self.endpoint = endpoint
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.model = model
        self.max_tokens = max_tokens

        os.makedirs(self.cache_dir, exist_ok=True)

        # Stats
        self.cache_hits = 0
        self.cache_misses = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.errors = 0

    def _cache_key(self, system: str, messages: list[dict], model: str) -> str:
        content = json.dumps({'system': system, 'messages': messages,
                              'model': model}, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()

    def _cache_path(self, key: str) -> str:
        subdir = os.path.join(self.cache_dir, key[:2])
        os.makedirs(subdir, exist_ok=True)
        return os.path.join(subdir, f"{key}.json")

    def _get_cached(self, key: str) -> Optional[str]:
        path = self._cache_path(key)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            self.cache_hits += 1
            return data.get('response')
        return None

    def _set_cached(self, key: str, response: str, metadata: dict = None):
        path = self._cache_path(key)
        data = {'response': response, 'timestamp': time.time(), 'model': self.model}
        if metadata:
            data.update(metadata)
        with open(path, 'w') as f:
            json.dump(data, f)

    def message(self, system: str, messages: list[dict],
                max_tokens: int = None, use_cache: bool = True) -> Optional[str]:
        """
        Send a message to Claude via Azure AI Foundry.

        Args:
            system: System prompt
            messages: List of {role, content} message dicts
            max_tokens: Override default max_tokens
            use_cache: Whether to check/store cache

        Returns:
            The assistant's response text, or None on failure
        """
        tokens = max_tokens or self.max_tokens

        if use_cache:
            key = self._cache_key(system, messages, self.model)
            cached = self._get_cached(key)
            if cached is not None:
                return cached

        payload = {
            "model": self.model,
            "max_tokens": tokens,
            "system": system,
            "messages": messages,
        }

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, context=_SSL_CTX, timeout=300) as resp:
                    result = json.loads(resp.read().decode())

                # Extract text from content blocks
                content_blocks = result.get('content', [])
                response_text = ''.join(
                    b.get('text', '') for b in content_blocks if b.get('type') == 'text'
                )

                usage = result.get('usage', {})
                self.input_tokens += usage.get('input_tokens', 0)
                self.output_tokens += usage.get('output_tokens', 0)
                self.cache_misses += 1

                if use_cache:
                    self._set_cached(key, response_text, {'usage': usage})

                return response_text

            except urllib.error.HTTPError as e:
                body = e.read().decode() if hasattr(e, 'read') else ''
                if e.code == 429:
                    # Rate limited — back off
                    wait = min(2 ** (attempt + 2), 60)
                    print(f"  Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                elif e.code == 529:
                    # Overloaded
                    wait = min(2 ** (attempt + 2), 60)
                    print(f"  API overloaded, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                else:
                    self.errors += 1
                    print(f"  HTTP {e.code}: {body[:200]}")
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                    return None
            except urllib.error.URLError as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                self.errors += 1
                print(f"  Request failed after 3 attempts: {e}")
                return None
            except (KeyError, json.JSONDecodeError) as e:
                self.errors += 1
                print(f"  Response parse error: {e}")
                return None

    def message_json(self, system: str, messages: list[dict], **kwargs) -> Optional[dict]:
        """Send a message and parse the response as JSON."""
        response = self.message(system, messages, **kwargs)
        if response is None:
            return None

        text = response.strip()
        if text.startswith('```'):
            first_newline = text.index('\n') if '\n' in text else 3
            text = text[first_newline + 1:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Find JSON object
            start = text.find('{')
            end = text.rfind('}')
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass
            self.errors += 1
            return None

    def is_available(self) -> bool:
        """Test connectivity with a minimal request."""
        try:
            result = self.message(
                "You are a test.",
                [{"role": "user", "content": "Reply with exactly: OK"}],
                max_tokens=10,
                use_cache=False,
            )
            return result is not None and 'OK' in (result or '')
        except Exception:
            return False

    def stats(self) -> dict:
        return {
            'model': self.model,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'input_tokens': self.input_tokens,
            'output_tokens': self.output_tokens,
            'errors': self.errors,
            'cache_hit_rate': self.cache_hits / max(1, self.cache_hits + self.cache_misses),
            'estimated_cost': (self.input_tokens / 1_000_000 * 3 +
                               self.output_tokens / 1_000_000 * 15),
        }


if __name__ == '__main__':
    client = ClaudeClient()
    print(f"Model: {client.model}")
    print(f"Endpoint: {client.endpoint}")
    print("Testing connectivity...")
    if client.is_available():
        print("Claude via Azure AI Foundry is available!")
        print(f"Stats: {json.dumps(client.stats(), indent=2)}")
    else:
        print("Connection failed.")
