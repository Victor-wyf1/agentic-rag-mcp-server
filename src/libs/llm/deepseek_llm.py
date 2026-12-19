"""DeepSeek LLM implementation.

This module provides the DeepSeek LLM implementation that works with
DeepSeek's API. DeepSeek uses an OpenAI-compatible API format but with
its own endpoint and authentication.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Iterator, List, Optional

from src.core.deepseek_credentials import get_deepseek_api_key
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class DeepSeekLLMError(RuntimeError):
    """Raised when DeepSeek API call fails."""


class DeepSeekLLM(BaseLLM):
    """DeepSeek LLM provider implementation.
    
    This class implements the BaseLLM interface for DeepSeek's chat API.
    DeepSeek provides an OpenAI-compatible API with its own endpoint.
    
    Attributes:
        api_key: The API key for authentication.
        base_url: The base URL for the API.
        model: The model identifier to use.
        default_temperature: Default temperature for generation.
        default_max_tokens: Default max tokens for generation.
    
    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> llm = DeepSeekLLM(settings)
        >>> response = llm.chat([Message(role='user', content='Hello')])
    """
    
    DEFAULT_BASE_URL = "https://api.deepseek.com"
    supports_streaming = True
    
    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the DeepSeek LLM provider.
        
        Args:
            settings: Application settings containing LLM configuration.
            api_key: Optional API key override (falls back to env var DEEPSEEK_API_KEY).
            base_url: Optional base URL override.settings.llm.api_key,
                the DEEPSEEK_API_KEY environment variable, then the macOS Keychain
            **kwargs: Additional configuration overrides.
        
        Raises:
            ValueError: If API key is not provided and not found in environment.
        """
        self.model = settings.llm.model
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens
        
        # API key: explicit > settings > env var > macOS Keychain
        self.api_key = (
            api_key
            or getattr(settings.llm, "api_key", None)
            or get_deepseek_api_key()
        )
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key not provided. Run "
                "`python scripts/configure_deepseek_keychain.py` to store it in the "
                "macOS Keychain, set the DEEPSEEK_API_KEY environment variable, or pass "
                "api_key parameter."
            )
        
        # Base URL: explicit > default
        self.base_url = base_url or self.DEFAULT_BASE_URL
        
        # Store any additional kwargs for future use
        self._extra_config = kwargs
    
    def chat(
        self,
        messages: List[Message],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """Generate a chat completion using DeepSeek API.
        
        Args:
            messages: List of conversation messages.
            trace: Optional TraceContext for observability (reserved for Stage F).
            **kwargs: Override parameters (temperature, max_tokens, etc.).
        
        Returns:
            ChatResponse with generated content and metadata.
        
        Raises:
            ValueError: If messages are invalid.
            DeepSeekLLMError: If API call fails.
        """
        # Validate input
        self.validate_messages(messages)
        
        # Prepare request parameters
        temperature = kwargs.get("temperature", self.default_temperature)
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        model = kwargs.get("model", self.model)
        
        # Convert messages to API format
        api_messages = [{"role": m.role, "content": m.content} for m in messages]
        
        # Make API call
        try:
            response_data = self._call_api(
                messages=api_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            # Parse response
            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage")
            
            return ChatResponse(
                content=content,
                model=response_data.get("model", model),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise DeepSeekLLMError(
                f"[DeepSeek] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, DeepSeekLLMError):
                raise
            raise DeepSeekLLMError(
                f"[DeepSeek] API call failed: {type(e).__name__}: {e}"
            ) from e
    
    def _call_api(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        """Make the actual API call to DeepSeek.
        
        This method is separated to allow easy mocking in tests.
        
        Args:
            messages: Messages in API format.
            model: Model identifier.
            temperature: Generation temperature.
            max_tokens: Maximum tokens to generate.
        
        Returns:
            Raw API response as dictionary.
        
        Raises:
            DeepSeekLLMError: If the API call fails.
        """
        import httpx
        
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        try:
            with httpx.Client(timeout=self._extra_config.get("timeout_seconds", 60.0)) as client:
                response = client.post(url, json=payload, headers=headers)
                
                if response.status_code != 200:
                    error_detail = self._parse_error_response(response)
                    raise DeepSeekLLMError(
                        f"[DeepSeek] API error (HTTP {response.status_code}): {error_detail}"
                    )
                
                return response.json()
        except httpx.TimeoutException as e:
            raise DeepSeekLLMError(
                "[DeepSeek] Request timed out after 60 seconds"
            ) from e
        except httpx.RequestError as e:
            raise DeepSeekLLMError(
                f"[DeepSeek] Connection failed: {type(e).__name__}: {e}"
            ) from e

    def stream_chat(
        self,
        messages: List[Message],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Yield text deltas from DeepSeek's chat-completions SSE stream."""
        self.validate_messages(messages)
        api_messages = [{"role": message.role, "content": message.content} for message in messages]
        try:
            yield from self._stream_api(
                messages=api_messages,
                model=kwargs.get("model", self.model),
                temperature=kwargs.get("temperature", self.default_temperature),
                max_tokens=kwargs.get("max_tokens", self.default_max_tokens),
            )
        except DeepSeekLLMError:
            raise
        except Exception as exc:
            raise DeepSeekLLMError(
                f"[DeepSeek] Streaming API call failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _stream_api(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        import httpx

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code != 200:
                        response.read()
                        detail = self._parse_error_response(response)
                        raise DeepSeekLLMError(
                            f"[DeepSeek] API error (HTTP {response.status_code}): {detail}"
                        )
                    yield from _iter_sse_content(response.iter_lines())
        except httpx.TimeoutException as exc:
            raise DeepSeekLLMError("[DeepSeek] Streaming request timed out after 60 seconds") from exc
        except httpx.RequestError as exc:
            raise DeepSeekLLMError(
                f"[DeepSeek] Streaming connection failed: {type(exc).__name__}: {exc}"
            ) from exc
    
    def _parse_error_response(self, response: Any) -> str:
        """Parse error details from API response.
        
        Args:
            response: The HTTP response object.
        
        Returns:
            Human-readable error message.
        """
        try:
            error_data = response.json()
            if "error" in error_data:
                error = error_data["error"]
                if isinstance(error, dict):
                    return error.get("message", str(error))
                return str(error)
            return response.text
        except Exception:
            return response.text or "Unknown error"


def _iter_sse_content(lines: Iterable[str]) -> Iterator[str]:
    """Extract text deltas from OpenAI-compatible SSE event lines."""
    for line in lines:
        if not line or not line.startswith("data:"):
            continue
        payload_text = line[5:].strip()
        if payload_text == "[DONE]":
            return
        try:
            event = json.loads(payload_text)
        except json.JSONDecodeError as exc:
            raise DeepSeekLLMError("[DeepSeek] Invalid JSON in streaming response") from exc

        choices = event.get("choices") or []
        if not choices:
            continue
        content = (choices[0].get("delta") or {}).get("content")
        if isinstance(content, str) and content:
            yield content
