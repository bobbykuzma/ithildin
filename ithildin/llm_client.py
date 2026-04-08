"""
LM Studio client with disk-based caching.

Connects to LM Studio's OpenAI-compatible API (default: localhost:1234)
and caches responses to avoid reprocessing identical inputs.
"""

import hashlib
import json
import os
import time
import urllib.request
import urllib.error
from typing import Optional


DEFAULT_BASE_URL = "http://localhost:1234/v1"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.llm_cache')


class LLMClient:
    """Client for LM Studio with disk caching and retry logic."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL,
                 cache_dir: str = CACHE_DIR,
                 model: str = "local-model",
                 temperature: float = 0.1,
                 max_tokens: int = 2048):
        self.base_url = base_url.rstrip('/')
        self.cache_dir = cache_dir
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        os.makedirs(self.cache_dir, exist_ok=True)

        # Stats
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_tokens = 0
        self.errors = 0

    def _cache_key(self, messages: list[dict], temperature: float) -> str:
        """Generate a stable cache key from the request."""
        content = json.dumps(messages, sort_keys=True) + f"|t={temperature}"
        return hashlib.sha256(content.encode()).hexdigest()

    def _cache_path(self, key: str) -> str:
        # Use first 2 chars as subdirectory for filesystem friendliness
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
        data = {
            'response': response,
            'timestamp': time.time(),
            'model': self.model,
        }
        if metadata:
            data.update(metadata)
        with open(path, 'w') as f:
            json.dump(data, f)

    def chat(self, messages: list[dict], temperature: float = None,
             max_tokens: int = None, use_cache: bool = True) -> Optional[str]:
        """
        Send a chat completion request to LM Studio.

        Args:
            messages: List of {role, content} message dicts
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            use_cache: Whether to check/store cache

        Returns:
            The assistant's response text, or None on failure
        """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        # Check cache
        if use_cache:
            key = self._cache_key(messages, temp)
            cached = self._get_cached(key)
            if cached is not None:
                return cached

        # Build request
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
            "stream": False,
        }

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        # Send with retry
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    result = json.loads(resp.read().decode())

                response_text = result['choices'][0]['message']['content']
                usage = result.get('usage', {})
                self.total_tokens += usage.get('total_tokens', 0)
                self.cache_misses += 1

                # Cache the result
                if use_cache:
                    self._set_cached(key, response_text, {'usage': usage})

                return response_text

            except urllib.error.URLError as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                self.errors += 1
                print(f"LLM request failed after 3 attempts: {e}")
                return None
            except (KeyError, json.JSONDecodeError) as e:
                self.errors += 1
                print(f"LLM response parse error: {e}")
                return None

    def chat_json(self, messages: list[dict], **kwargs) -> Optional[dict]:
        """
        Send a chat request and parse the response as JSON.
        Handles markdown code fences and other common LLM output wrapping.
        """
        response = self.chat(messages, **kwargs)
        if response is None:
            return None

        # Strip markdown code fences if present
        text = response.strip()
        if text.startswith('```'):
            # Remove opening fence (with optional language tag)
            first_newline = text.index('\n')
            text = text[first_newline + 1:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the response
            start = text.find('{')
            end = text.rfind('}')
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass
            # Try array
            start = text.find('[')
            end = text.rfind(']')
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass

            self.errors += 1
            return None

    def is_available(self) -> bool:
        """Check if LM Studio is running and responding."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/models",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                result = json.loads(resp.read().decode())
                models = result.get('data', [])
                if models:
                    # Auto-detect model name
                    self.model = models[0].get('id', self.model)
                    return True
        except Exception:
            pass
        return False

    def stats(self) -> dict:
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'total_tokens': self.total_tokens,
            'errors': self.errors,
            'cache_hit_rate': (self.cache_hits / max(1, self.cache_hits + self.cache_misses)),
        }

    def clear_cache(self):
        """Remove all cached responses."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)
            print("Cache cleared")


if __name__ == '__main__':
    client = LLMClient()
    if client.is_available():
        print(f"LM Studio is available, model: {client.model}")
        response = client.chat([
            {"role": "user", "content": "Say 'hello' in JSON format: {\"greeting\": \"...\"}"}
        ])
        print(f"Response: {response}")
        print(f"Stats: {client.stats()}")
    else:
        print("LM Studio is not available at", client.base_url)
        print("Start LM Studio and load a model (recommended: Qwen2.5-14B-Instruct)")
