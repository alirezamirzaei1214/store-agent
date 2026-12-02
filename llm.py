"""LLM layer: the ONLY file that talks to the OpenAI API.

Responsibility: wrap the official openai SDK, handle tool-calling responses,
network/timeout/auth errors, and never leak the API key in messages.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import config

logger = logging.getLogger("store-agent.llm")


class LLMError(Exception):
    """Base error for LLM problems (safe to show: no key material inside)."""


class LLMAuthError(LLMError):
    """Invalid or missing API key."""


class LLMNetworkError(LLMError):
    """Network problem, DNS failure or timeout."""


class LLMResponseError(LLMError):
    """API answered with an error (rate limit, bad model name, etc.)."""


def create_client():
    """Create the OpenAI client from config. Raises LLMError subclasses."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMError(
            "The 'openai' package is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    if not config.LLM_API_KEY:
        raise LLMAuthError(
            "LLM_API_KEY is missing. Put your key in the .env file "
            "(copy .env.example first)."
        )

    try:
        kwargs: dict[str, Any] = {
            "api_key": config.LLM_API_KEY,
            "timeout": config.LLM_TIMEOUT_SECONDS,
        }
        if config.LLM_BASE_URL:
            kwargs["base_url"] = config.LLM_BASE_URL
        return OpenAI(**kwargs)
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"Failed to create OpenAI client: {type(exc).__name__}") from exc


def _translate_api_error(exc: Exception) -> LLMError:
    """Map openai SDK exceptions to our safe error types."""
    try:
        import openai
    except ImportError:
        return LLMError(f"LLM call failed: {type(exc).__name__}")

    if isinstance(exc, openai.AuthenticationError):
        return LLMAuthError("OpenAI rejected the API key. Check LLM_API_KEY in .env.")
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return LLMNetworkError(
            "Could not reach the OpenAI API (network problem or timeout). "
            "Check your internet connection and try again."
        )
    if isinstance(exc, openai.RateLimitError):
        return LLMResponseError(
            "Rate limit / quota reached on the OpenAI account. Try again later."
        )
    if isinstance(exc, openai.APIStatusError):
        return LLMResponseError(f"OpenAI API error {exc.status_code}. Check LLM_MODEL name.")
    return LLMError(f"LLM call failed: {type(exc).__name__}")


def chat(messages: list[dict[str, Any]], tools: Optional[list[dict]] = None,
         client: Optional[Any] = None) -> dict[str, Any]:
    """Send a chat completion request.

    Returns a dict:
      {"finish_reason": "stop"|"tool_calls", "content": str|None,
       "tool_calls": [ {id, name, arguments(str-json)} ] | []}
    Raises LLMError subclasses on failure. Never raises raw SDK errors.
    """
    if client is None:
        client = create_client()

    request_kwargs: dict[str, Any] = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "temperature": config.LLM_TEMPERATURE,
    }
    if tools:
        request_kwargs["tools"] = tools
        request_kwargs["tool_choice"] = "auto"

    try:
        response = client.chat.completions.create(**request_kwargs)
    except Exception as exc:  # noqa: BLE001
        raise _translate_api_error(exc) from exc

    try:
        choice = response.choices[0]
        message = choice.message
    except (IndexError, AttributeError) as exc:
        raise LLMResponseError("OpenAI returned an unexpected response shape.") from exc

    tool_calls: list[dict[str, Any]] = []
    if getattr(message, "tool_calls", None):
        for call in message.tool_calls:
            tool_calls.append({
                "id": call.id,
                "name": call.function.name,
                "arguments": call.function.arguments,
            })

    return {
        "finish_reason": choice.finish_reason,
        "content": message.content,
        "tool_calls": tool_calls,
    }
