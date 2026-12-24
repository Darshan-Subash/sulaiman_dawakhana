"""Runs the per-request ADK chat agent and persists its conversation turn."""

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

import httpx
from google.adk.agents import Agent, RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from backend.core.settings import Settings, get_settings
from backend.core.database.repositories import (
    ConversationRepository,
    MessageRepository,
    PredictionRepository,
    UploadedTestReportRepository,
)
from backend.shared.llm.gemini_client import (
    GeminiClientError,
    GeminiConfigurationError,
    GeminiMalformedResponseError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from backend.shared.llm.groq_client import (
    GroqClient,
    GroqClientError,
    GroqConfigurationError,
)
from backend.guardrails.agent_limits import (
    ALLOWED_TOOL_NAMES,
    CONFIRMATION_MARKER,
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    RECENT_MESSAGE_LIMIT,
    asks_to_confirm,
    is_confirmation_message,
    says_yes_to_summary,
    summary_shown_since_last_result,
    without_confirm_requests,
)
from backend.guardrails.context_limits import readable_reports, trimmed_history
from backend.guardrails.output_checks import check_reply
from backend.guardrails.prompt_rules import AGENT_INSTRUCTIONS
from backend.guardrails.result_protection import (
    authoritative_result_line,
    missing_values_note,
    explainable_result,
)
from backend.models.agent_tools import (
    AgentToolContext,
    AgentToolExecutionError,
    create_agent_tools,
    groq_tool,
)
from backend.shared.preprocessing.text_preprocessing import (
    TEXT_FEATURE_NAMES,
    enough_values_to_predict,
    given_fields,
    missing_fields,
)
from backend.modules.assessment.public import announcement, ask_next, assess
from backend.core.http.errors import PredictionNotFoundError
from backend.modules.prediction.public import PredictionService

logger = logging.getLogger(__name__)

# Re-exported for callers and tests that import them from here.
__all__ = ["AGENT_INSTRUCTIONS", "AgentService", "CONFIRMATION_MARKER"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# Words that, next to a number, mean the user is giving blood-test values.
_VALUE_WORDS = frozenset(name.lower() for name in TEXT_FEATURE_NAMES) | {
    "age", "year", "years", "old", "male", "female", "sex",
}


def _mentions_values(message: str) -> bool:
    """True when the message has a number and a field word, e.g. "hemoglobin 13.2"."""
    words = set(re.findall(r"[a-z]+", message.lower()))
    return bool(re.search(r"\d", message)) and bool(words & _VALUE_WORDS)


def _confirmation_summary(values: dict[str, Any]) -> str:
    summary = "; ".join(f"{name}: {values[name]}" for name in given_fields(values))
    missing = missing_fields(values)
    gaps = (
        f"Not given: {', '.join(missing)}. You can send these first, or I can run "
        "the prediction without them. "
        if missing
        else ""
    )
    return (
        f"Please review these collected values: {summary}. {gaps}"
        f"{CONFIRMATION_MARKER}"
    )


def _translate_provider_error(exception: Exception) -> GeminiClientError:
    if isinstance(exception, GeminiClientError):
        return exception
    if isinstance(
        exception,
        (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException),
    ):
        return GeminiTimeoutError()
    if isinstance(exception, (httpx.ConnectError, ConnectionError)):
        return GeminiUnavailableError()

    try:
        status_code = int(getattr(exception, "code", 0))
    except (TypeError, ValueError):
        status_code = 0
    if status_code in {408, 504}:
        return GeminiTimeoutError()
    if status_code in {429, 500, 502, 503}:
        return GeminiUnavailableError()
    return GeminiClientError()


class AgentService:
    def __init__(
        self,
        database: Any,
        *,
        conversations: ConversationRepository | None = None,
        messages: MessageRepository | None = None,
        predictions: PredictionRepository | None = None,
        prediction_service: PredictionService | None = None,
        reports: UploadedTestReportRepository | None = None,
        settings_provider: Callable[[], Settings] = get_settings,
        agent_factory: Callable[..., Any] | None = None,
        runner_factory: Callable[..., Any] | None = None,
        session_service_factory: Callable[[], Any] | None = None,
        function_tool_factory: Callable[..., Any] | None = None,
        run_config_factory: Callable[..., Any] | None = None,
        groq_client: GroqClient | None = None,
    ) -> None:
        self.database = database
        self.conversations = (
            conversations
            if conversations is not None
            else ConversationRepository(database)
        )
        self.messages = (
            messages if messages is not None else MessageRepository(database)
        )
        self.predictions = (
            predictions
            if predictions is not None
            else PredictionRepository(database)
        )
        self.prediction_service = (
            prediction_service
            if prediction_service is not None
            else PredictionService(database)
        )
        self.reports = (
            reports if reports is not None else UploadedTestReportRepository(database)
        )
        self.settings_provider = settings_provider
        self.agent_factory = agent_factory if agent_factory is not None else Agent
        self.runner_factory = runner_factory if runner_factory is not None else Runner
        self.session_service_factory = (
            session_service_factory
            if session_service_factory is not None
            else InMemorySessionService
        )
        self.function_tool_factory = function_tool_factory
        self.run_config_factory = (
            run_config_factory if run_config_factory is not None else RunConfig
        )
        self.groq_client = groq_client

    async def _ensure_conversation(self, conversation_id: str | None) -> str:
        conversation_id = conversation_id or f"conv_{uuid4().hex}"
        existing = await self.conversations.find_by_application_id(
            "conversation_id", conversation_id
        )
        if existing is None:
            now = utc_now()
            await self.conversations.insert(
                {
                    "conversation_id": conversation_id,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        return conversation_id

    async def _run_groq_tool_loop(
        self,
        client: Any,
        prompt: str,
        context: AgentToolContext,
        require_tool_first: bool = False,
    ) -> str:
        """Let the model call the agent tools until it gives a text reply.

        This is the production path. The tools enforce the same rules as in the
        ADK path (validation, the CONFIRM gate, one prediction per request), and
        the loop is capped at MAX_LLM_CALLS model calls. When the message holds
        values (require_tool_first), the first step must be a tool call: models
        otherwise sometimes say they saved values without calling the tool.
        """
        tools = {
            tool.name: tool
            for tool in create_agent_tools(context, function_tool_factory=groq_tool)
        }
        specs = [tool.spec() for tool in tools.values()]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ]
        for step in range(MAX_LLM_CALLS):
            tool_choice = "required" if require_tool_first and step == 0 else "auto"
            reply = await client.complete_with_tools(messages, specs, tool_choice)
            calls = reply.get("tool_calls") or []
            if not calls:
                if context.execution_error is not None:
                    raise context.execution_error
                text = reply.get("content")
                if not isinstance(text, str) or not text.strip():
                    raise GeminiMalformedResponseError()
                return text.strip()
            messages.append(
                {"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls}
            )
            for call in calls:
                result = await self._run_groq_tool_call(tools, call, context)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )
            if context.execution_error is not None:
                raise context.execution_error
        raise GeminiMalformedResponseError()

    @staticmethod
    async def _run_groq_tool_call(
        tools: dict[str, Any], call: dict[str, Any], context: AgentToolContext
    ) -> dict[str, Any]:
        function = call.get("function") or {}
        tool = tools.get(function.get("name"))
        if tool is None or tool.name not in ALLOWED_TOOL_NAMES:
            context.execution_error = AgentToolExecutionError()
            return {"ok": False, "error": {"code": "UNKNOWN_TOOL", "message": "No such tool."}}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            return {
                "ok": False,
                "error": {"code": "SCHEMA_VALIDATION_ERROR", "message": "Arguments must be a JSON object."},
            }
        try:
            return await tool.function(**arguments)
        except TypeError:
            return {
                "ok": False,
                "error": {"code": "SCHEMA_VALIDATION_ERROR", "message": "Unexpected arguments."},
            }

    async def _run_agent(
        self,
        message: str,
        conversation_id: str,
        history: list[dict[str, Any]],
        context: AgentToolContext,
        settings: Settings,
        recorded_prediction: dict[str, Any] | None = None,
        reports: list[dict[str, str]] | None = None,
    ) -> str:
        if self.runner_factory is Runner:
            client = self.groq_client or GroqClient(
                api_key=settings.groq_api_key or settings.gemini_api_key,
                model=settings.groq_model or settings.gemini_model,
                timeout_ms=settings.groq_timeout_ms or settings.gemini_timeout_ms,
            )
            prompt = json.dumps(
                {
                    "recent_messages": trimmed_history(history, RECENT_MESSAGE_LIMIT),
                    "collected_values": context.current_values,
                    "recorded_prediction": recorded_prediction,
                    "uploaded_test_reports": reports or [],
                    "current_user_message": message,
                },
                ensure_ascii=False,
            )
            return await asyncio.wait_for(
                self._run_groq_tool_loop(
                    client, prompt, context, require_tool_first=_mentions_values(message)
                ),
                timeout=settings.groq_timeout_ms / 1000,
            )

        tools = create_agent_tools(
            context,
            function_tool_factory=(
                self.function_tool_factory
                if self.function_tool_factory is not None
                else FunctionTool
            ),
        )
        agent = self.agent_factory(
            name="covid_chat_agent",
            description="Collects blood-count values and explains recorded model results.",
            model=settings.gemini_model,
            instruction=AGENT_INSTRUCTIONS,
            tools=tools,
        )
        session_service = self.session_service_factory()
        scratchpad = {
            "collected_values": context.current_values,
            "recent_messages": trimmed_history(history, RECENT_MESSAGE_LIMIT),
        }
        session = await session_service.create_session(
            app_name=settings.app_name,
            user_id=conversation_id,
            state=scratchpad,
        )
        current_turn = json.dumps(
            {
                "recent_messages": scratchpad["recent_messages"],
                "collected_values": context.current_values,
                "recorded_prediction": recorded_prediction,
                "uploaded_test_reports": reports or [],
                "current_user_message": message,
            },
            ensure_ascii=False,
        )
        runner = self.runner_factory(
            app_name=settings.app_name,
            agent=agent,
            session_service=session_service,
        )

        async def collect_final_text() -> list[str]:
            final_text: list[str] = []
            async for event in runner.run_async(
                user_id=conversation_id,
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=current_turn)],
                ),
                run_config=self.run_config_factory(max_llm_calls=MAX_LLM_CALLS),
            ):
                for function_call in event.get_function_calls():
                    if function_call.name not in ALLOWED_TOOL_NAMES:
                        context.execution_error = AgentToolExecutionError()
                if event.is_final_response():
                    content = getattr(event, "content", None)
                    for part in getattr(content, "parts", None) or []:
                        text = getattr(part, "text", None)
                        if isinstance(text, str) and text.strip():
                            final_text.append(text.strip())
            return final_text

        final_text = await asyncio.wait_for(
            collect_final_text(),
            timeout=settings.gemini_timeout_ms / 1000,
        )

        if context.execution_error is not None:
            raise context.execution_error
        if not final_text:
            raise GeminiMalformedResponseError()
        return "\n".join(final_text)

    async def _confirm_and_predict(
        self, context: AgentToolContext
    ) -> dict[str, Any] | None:
        """Run confirm_values then predict_text; the result as the AI may see it."""
        tools = {
            tool.__name__: tool
            for tool in create_agent_tools(context, function_tool_factory=lambda f: f)
        }
        confirmed = await tools["confirm_values"]()
        if not confirmed.get("ok"):
            return None
        predicted = await tools["predict_text"]()
        if not predicted.get("ok"):
            return None
        return predicted["recorded_prediction"]

    async def send_message(
        self,
        message: str,
        conversation_id: str | None = None,
        prediction_id: str | None = None,
    ) -> dict[str, Any]:
        conversation_id = await self._ensure_conversation(conversation_id)
        settings = self.settings_provider()
        if (
            not (settings.groq_api_key or settings.gemini_api_key)
            or (settings.groq_timeout_ms or settings.gemini_timeout_ms) <= 0
        ):
            raise GroqConfigurationError()

        focused = None
        if prediction_id:
            focused = await self.predictions.find_by_application_id(
                "prediction_id", prediction_id
            )
            if focused is None or focused.get("conversation_id") != conversation_id:
                raise PredictionNotFoundError()
        recorded_prediction = explainable_result(focused) if focused else None

        history = await self.messages.list_for_conversation(conversation_id)
        initial_values = await self.conversations.get_collected_values(
            conversation_id
        )
        if initial_values.get("confirmation_status") == "confirmed" or (
            initial_values.get("confirmation_status") == "collecting"
            and enough_values_to_predict(initial_values)
        ):
            # "collecting" with enough values was saved when every value was
            # required; "confirmed" is left over from a run that failed after
            # confirming. Either would refuse every CONFIRM: recompute it.
            await self.conversations.reset_confirmation(conversation_id)
            initial_values = await self.conversations.get_collected_values(
                conversation_id
            )
        initial_status = initial_values.get("confirmation_status")
        summary_shown = summary_shown_since_last_result(history)

        tool_context = AgentToolContext(
            conversation_id=conversation_id,
            conversations=self.conversations,
            predictions=self.predictions,
            prediction_service=self.prediction_service,
            initial_confirmation_status=initial_status,
            confirmation_summary_shown_at_start=summary_shown,
            current_values=initial_values,
            user_confirmed_in_message=(
                is_confirmation_message(message)
                or says_yes_to_summary(message, history)
            ),
            tool_call_limit=MAX_TOOL_CALLS,
        )
        if (
            tool_context.user_confirmed_in_message
            and initial_status == "awaiting_confirmation"
            and summary_shown
            and enough_values_to_predict(initial_values)
        ):
            # The user confirmed the values they were shown: confirm and run the
            # model here, so the result never depends on the AI calling the tools.
            result = await self._confirm_and_predict(tool_context)
            if result is not None:
                recorded_prediction = result
        try:
            reply = await self._run_agent(
                message,
                conversation_id,
                history,
                tool_context,
                settings,
                recorded_prediction,
                readable_reports(
                    await self.reports.list_for_conversation(conversation_id)
                ),
            )
        except (GeminiClientError, GroqClientError):
            raise
        except Exception as exc:
            raise _translate_provider_error(exc) from exc

        new_result = tool_context.recorded_prediction
        reply = check_reply(
            reply, has_recorded_result=focused is not None or new_result is not None
        )
        if new_result is not None:
            if assess(new_result)["level"] == "questions":
                # The fixed follow-up questions take over; ChatService scores the answers.
                await self.predictions.save_follow_up(
                    new_result["prediction_id"], ask_next(None)
                )
                authoritative_line = announcement(new_result)
            else:
                authoritative_line = authoritative_result_line(new_result)
            if authoritative_line not in reply:
                reply = f"{reply}\n\n{authoritative_line}"
            note = missing_values_note(new_result)
            if note and note not in reply:
                reply = f"{reply}\n\n{note}"
        elif (
            # Values changed, or CONFIRM was sent or asked for before the summary was
            # shown: show it, so that the user's next CONFIRM runs the model.
            (
                tool_context.changed_value_fields
                or (
                    not summary_shown
                    and (
                        tool_context.user_confirmed_in_message
                        or asks_to_confirm(reply)
                    )
                )
            )
            and tool_context.current_values.get("confirmation_status")
            == "awaiting_confirmation"
            and enough_values_to_predict(tool_context.current_values)
        ):
            summary = _confirmation_summary(tool_context.current_values)
            if summary not in reply:
                reply = f"{without_confirm_requests(reply)}\n\n{summary}".strip()

        user_created_at = utc_now()
        await self.messages.insert(
            {
                "message_id": f"msg_{uuid4().hex}",
                "conversation_id": conversation_id,
                "role": "user",
                "content": message,
                "message_type": "text",
                "prediction_id": prediction_id,
                "created_at": user_created_at,
            }
        )
        created_at = utc_now()
        assistant_message_id = f"msg_{uuid4().hex}"
        assistant_prediction_id = (
            new_result["prediction_id"] if new_result else prediction_id
        )
        saved = await self.messages.insert(
            {
                "message_id": assistant_message_id,
                "conversation_id": conversation_id,
                "role": "assistant",
                "content": reply,
                "message_type": "guidance",
                "prediction_id": assistant_prediction_id,
                "created_at": created_at,
            }
        )
        # The store may move the time to keep the reply after the question.
        if isinstance(saved, dict) and saved.get("created_at"):
            created_at = saved["created_at"]
        await self.conversations.touch(conversation_id, created_at)
        return {
            "conversation_id": conversation_id,
            "message_id": assistant_message_id,
            "role": "assistant",
            "message": reply,
            "created_at": created_at,
            "prediction_id": new_result["prediction_id"] if new_result else None,
        }
