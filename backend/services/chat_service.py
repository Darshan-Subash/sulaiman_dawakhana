"""Conversation persistence and Groq-backed follow-up responses."""

import json
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

from backend.core.settings import get_settings
from backend.core.http.errors import PredictionNotFoundError
from backend.core.database.repositories import (
    ConversationRepository,
    MessageRepository,
    PredictionRepository,
    UploadedTestReportRepository,
)
from backend.shared.llm.groq_client import GroqClient
from backend.guardrails.context_limits import readable_reports, trimmed_history
from backend.guardrails.output_checks import check_reply
from backend.guardrails.prompt_rules import CHAT_SYSTEM_INSTRUCTION
from backend.guardrails.result_protection import explainable_result
from backend.modules.assessment.public import (
    announcement,
    ask_next,
    assess,
    next_question,
    parse_answer,
    record_answer,
)

HISTORY_MESSAGES = 10


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class GroqTextGenerator(Protocol):
    async def generate_content(
        self, prompt: str, system_instruction: str
    ) -> str: ...


class ChatService:
    def __init__(
        self,
        database: Any | None = None,
        groq_client: GroqTextGenerator | None = None,
        gemini_client: GroqTextGenerator | None = None,
    ) -> None:
        self.database = database
        self.conversations = ConversationRepository(database) if database is not None else None
        self.messages = MessageRepository(database) if database is not None else None
        self.predictions = PredictionRepository(database) if database is not None else None
        self.reports = (
            UploadedTestReportRepository(database) if database is not None else None
        )
        settings = get_settings()
        self.groq_client = groq_client or gemini_client or GroqClient(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout_ms=settings.groq_timeout_ms,
        )

    async def _ensure_conversation(self, conversation_id: str | None) -> str:
        conversation_id = conversation_id or f"conv_{uuid4().hex}"
        if self.conversations is not None:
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

    async def add_report(self, report: dict[str, Any]) -> str:
        """Save an uploaded report and show its text in the chat."""
        conversation_id = await self._ensure_conversation(report["conversation_id"])
        now = utc_now()
        await self.reports.insert(
            {**report, "conversation_id": conversation_id, "created_at": now}
        )
        text = report["extracted_text"]
        await self.messages.insert(
            {
                "message_id": f"msg_{uuid4().hex}",
                "conversation_id": conversation_id,
                "role": "assistant",
                "content": (
                    f"This is the text I read from {report['filename']}. Please check that "
                    f"it is right. You can now ask me about it.\n\n{text}"
                    if text
                    else f"I could not read any text in {report['filename']}."
                ),
                "message_type": "guidance",
                "prediction_id": None,
                "created_at": now,
            }
        )
        await self.conversations.touch(conversation_id, now)
        return conversation_id

    async def record_fixed_reply(
        self,
        message: str,
        reply: str,
        conversation_id: str | None = None,
        prediction_id: str | None = None,
    ) -> dict[str, Any]:
        """Save a user message with a reply written by code, without calling the AI."""
        conversation_id = await self._ensure_conversation(conversation_id)
        await self.messages.insert(
            {
                "message_id": f"msg_{uuid4().hex}",
                "conversation_id": conversation_id,
                "role": "user",
                "content": message,
                "message_type": "text",
                "prediction_id": prediction_id,
                "created_at": utc_now(),
            }
        )
        assistant_message_id = f"msg_{uuid4().hex}"
        created_at = utc_now()
        saved = await self.messages.insert(
            {
                "message_id": assistant_message_id,
                "conversation_id": conversation_id,
                "role": "assistant",
                "content": reply,
                "message_type": "guidance",
                "prediction_id": prediction_id,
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
            "prediction_id": None,
        }

    async def _readable_reports(self, conversation_id: str) -> list[dict[str, str]]:
        if self.reports is None:
            return []
        return readable_reports(await self.reports.list_for_conversation(conversation_id))

    async def _generate_reply(
        self,
        message: str,
        prediction: dict[str, Any] | None,
        history: list[dict[str, Any]],
        reports: list[dict[str, str]],
    ) -> str:
        assessment = assess(prediction) if prediction is not None else None
        recorded = explainable_result(prediction) if prediction is not None else None
        context = {
            "recorded_prediction": recorded,
            "assessment": assessment,
            "uploaded_test_reports": reports,
            "conversation_history": trimmed_history(history, HISTORY_MESSAGES),
            "current_user_message": message,
        }
        reply = await self.groq_client.generate_content(
            json.dumps(context, ensure_ascii=False),
            CHAT_SYSTEM_INSTRUCTION,
        )
        return check_reply(reply, has_recorded_result=prediction is not None)

    async def _reply(
        self,
        message: str,
        prediction: dict[str, Any] | None,
        history: list[dict[str, Any]],
        reports: list[dict[str, str]],
    ) -> str:
        if prediction is None or assess(prediction)["level"] != "questions":
            return await self._generate_reply(message, prediction, history, reports)

        follow_up = prediction.get("follow_up") or {}
        asked = follow_up.get("asked")
        answer = parse_answer(message) if asked else None
        if answer is None:
            explanation = await self._generate_reply(message, prediction, history, reports)
            follow_up = ask_next(follow_up)
            reply = f"{explanation}\n\n{next_question(follow_up).text}"
        else:
            follow_up = record_answer(follow_up, asked, answer)
            question = next_question(follow_up)
            reply = (
                f"Thank you. {question.text}"
                if question
                else announcement({**prediction, "follow_up": follow_up})
            )
        await self.predictions.save_follow_up(prediction["prediction_id"], follow_up)
        return reply

    async def send_message(
        self,
        message: str,
        conversation_id: str | None = None,
        prediction_id: str | None = None,
    ) -> dict[str, Any]:
        conversation_id = await self._ensure_conversation(conversation_id)
        history = await self.messages.list_for_conversation(conversation_id) if self.messages else []
        prediction = None
        if prediction_id:
            if self.predictions is None:
                raise PredictionNotFoundError()
            prediction = await self.predictions.find_by_application_id(
                "prediction_id", prediction_id
            )
            if (
                prediction is None
                or prediction.get("conversation_id") != conversation_id
            ):
                raise PredictionNotFoundError()
        now = utc_now()
        user_message_id = f"msg_{uuid4().hex}"
        if self.messages:
            await self.messages.insert(
                {
                    "message_id": user_message_id,
                    "conversation_id": conversation_id,
                    "role": "user",
                    "content": message,
                    "message_type": "text",
                    "prediction_id": prediction_id,
                    "created_at": now,
                }
            )
        reports = await self._readable_reports(conversation_id)
        reply = await self._reply(message, prediction, history, reports)
        assistant_message_id = f"msg_{uuid4().hex}"
        created_at = utc_now()
        if self.messages:
            saved = await self.messages.insert(
                {
                    "message_id": assistant_message_id,
                    "conversation_id": conversation_id,
                    "role": "assistant",
                    "content": reply,
                    "message_type": "guidance",
                    "prediction_id": prediction_id,
                    "created_at": created_at,
                }
            )
            # The store may move the time to keep the reply after the question.
            if isinstance(saved, dict) and saved.get("created_at"):
                created_at = saved["created_at"]
        if self.conversations:
            await self.conversations.touch(conversation_id, created_at)
        return {
            "conversation_id": conversation_id,
            "message_id": assistant_message_id,
            "role": "assistant",
            "message": reply,
            "created_at": created_at,
        }
