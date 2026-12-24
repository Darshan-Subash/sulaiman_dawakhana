"""Groq chat-completions client with bounded requests and safe provider errors."""

import asyncio
import base64
import logging
from typing import Any

import httpx


logger = logging.getLogger(__name__)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
# Without a cap, Groq estimates the reply size and rejects requests whose estimate
# is over the model's output-tokens-per-minute limit (1000 on the free tier).
MAX_REPLY_TOKENS = 600


def _log_provider_failure(response: httpx.Response) -> None:
    """Record why Groq refused a request; the API response hides this detail."""
    if response.status_code in {200, 201}:
        return
    try:
        error = response.json()["error"]
        detail = f"{error.get('code')}: {error.get('message')}"
    except (AttributeError, KeyError, TypeError, ValueError):
        detail = "no error details"
    logger.warning("Groq returned HTTP %s (%s)", response.status_code, detail)


class GroqClientError(Exception):
    status_code = 502
    api_code = "AI_PROVIDER_ERROR"
    public_message = "The AI provider could not complete the request."

    def __init__(self) -> None:
        super().__init__(self.public_message)


class GroqConfigurationError(GroqClientError):
    status_code = 503
    api_code = "AI_CONFIGURATION_ERROR"
    public_message = "GROQ_API_KEY is not configured."


class GroqUnavailableError(GroqClientError):
    status_code = 503
    api_code = "AI_SERVICE_UNAVAILABLE"
    public_message = "The AI service is temporarily unavailable."


class GroqTimeoutError(GroqClientError):
    status_code = 504
    api_code = "UPSTREAM_TIMEOUT"
    public_message = "The AI service did not respond in time."


class GroqMalformedResponseError(GroqClientError):
    public_message = "The AI service returned an unusable response."


class GroqClient:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        timeout_ms: int = 20_000,
        sdk_client: Any | None = None,
        provider_error_types: tuple[type[Exception], ...] = (),
    ) -> None:
        self.api_key = api_key
        self.model = model.strip()
        self.timeout_ms = timeout_ms
        self.sdk_client = sdk_client
        self.provider_error_types = provider_error_types
        if timeout_ms <= 0:
            raise GroqConfigurationError()

    def _generate_with_sdk(self, prompt: str, system_instruction: str) -> str:
        response = self.sdk_client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={"system_instruction": system_instruction},
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise GroqMalformedResponseError()
        return text.strip()

    def _generate_with_http(self, prompt: str, system_instruction: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_completion_tokens": MAX_REPLY_TOKENS,
        }
        try:
            response = httpx.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout_ms / 1000,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise GroqTimeoutError() from exc
        except httpx.ConnectError as exc:
            raise GroqUnavailableError() from exc

        _log_provider_failure(response)
        if response.status_code == 408 or response.status_code == 504:
            raise GroqTimeoutError()
        if response.status_code in {429, 500, 502, 503}:
            raise GroqUnavailableError()
        if response.status_code not in {200, 201}:
            raise GroqClientError()

        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GroqMalformedResponseError() from exc
        if not isinstance(text, str) or not text.strip():
            raise GroqMalformedResponseError()
        return text.strip()

    async def generate_content(
        self,
        prompt: str,
        system_instruction: str,
    ) -> str:
        if not self.api_key or not self.model or self.timeout_ms <= 0:
            raise GroqConfigurationError()
        try:
            if self.sdk_client is not None:
                return await asyncio.to_thread(
                    self._generate_with_sdk,
                    prompt,
                    system_instruction,
                )
            return await asyncio.to_thread(
                self._generate_with_http,
                prompt,
                system_instruction,
            )
        except GroqClientError:
            raise
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise GroqTimeoutError() from exc
        except httpx.ConnectError as exc:
            raise GroqUnavailableError() from exc
        except self.provider_error_types as exc:
            code = getattr(exc, "code", None)
            if code in {408, 504}:
                raise GroqTimeoutError() from exc
            if code in {429, 500, 502, 503}:
                raise GroqUnavailableError() from exc
            raise GroqClientError() from exc

    def _complete_with_tools_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        try:
            response = httpx.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    # 0 keeps tool arguments as exact as possible.
                    "temperature": 0,
                },
                timeout=self.timeout_ms / 1000,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise GroqTimeoutError() from exc
        except httpx.ConnectError as exc:
            raise GroqUnavailableError() from exc
        _log_provider_failure(response)
        if response.status_code in {408, 504}:
            raise GroqTimeoutError()
        if response.status_code in {429, 500, 502, 503}:
            raise GroqUnavailableError()
        if response.status_code not in {200, 201}:
            raise GroqClientError()
        try:
            message = response.json()["choices"][0]["message"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GroqMalformedResponseError() from exc
        if not isinstance(message, dict):
            raise GroqMalformedResponseError()
        return message

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """One chat turn in which the model may answer or ask to call tools.

        Returns the model's message: either text in "content", or a list of
        "tool_calls" for the caller to run and send back. tool_choice "required"
        makes the model call a tool instead of answering in text.
        """
        if not self.api_key or not self.model or self.timeout_ms <= 0:
            raise GroqConfigurationError()
        return await asyncio.to_thread(
            self._complete_with_tools_sync, messages, tools, tool_choice
        )

    async def generate_image_content(
        self,
        data: bytes,
        content_type: str,
        prompt: str,
    ) -> str:
        if not self.api_key or not self.model or self.timeout_ms <= 0:
            raise GroqConfigurationError()
        encoded = base64.b64encode(data).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{content_type};base64,{encoded}"
                            },
                        },
                    ],
                }
            ],
            "temperature": 0,
        }
        try:
            response = await asyncio.to_thread(
                httpx.post,
                GROQ_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout_ms / 1000,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise GroqTimeoutError() from exc
        except httpx.ConnectError as exc:
            raise GroqUnavailableError() from exc
        _log_provider_failure(response)
        if response.status_code == 408 or response.status_code == 504:
            raise GroqTimeoutError()
        if response.status_code in {429, 500, 502, 503}:
            raise GroqUnavailableError()
        if response.status_code not in {200, 201}:
            raise GroqClientError()
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GroqMalformedResponseError() from exc
        if not isinstance(text, str) or not text.strip():
            raise GroqMalformedResponseError()
        return text.strip()

    def generate_image_content_sync(
        self,
        data: bytes,
        content_type: str,
        prompt: str,
    ) -> str:
        if not self.api_key or not self.model or self.timeout_ms <= 0:
            raise GroqConfigurationError()
        import base64

        encoded = base64.b64encode(data).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{content_type};base64,{encoded}"
                            },
                        },
                    ],
                }
            ],
            "temperature": 0,
        }
        try:
            response = httpx.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout_ms / 1000,
            )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise GroqTimeoutError() from exc
        except httpx.ConnectError as exc:
            raise GroqUnavailableError() from exc
        _log_provider_failure(response)
        if response.status_code == 408 or response.status_code == 504:
            raise GroqTimeoutError()
        if response.status_code in {429, 500, 502, 503}:
            raise GroqUnavailableError()
        if response.status_code not in {200, 201}:
            raise GroqClientError()
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GroqMalformedResponseError() from exc
        if not isinstance(text, str) or not text.strip():
            raise GroqMalformedResponseError()
        return text.strip()
