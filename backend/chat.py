import logging

from fastapi import APIRouter, Request

from backend.core.http.errors import api_error
from backend.core.database.repositories import (
    ConversationRepository,
    MessageRepository,
    PredictionRepository,
    UploadedCovidXrayRepository,
    UploadedTestReportRepository,
)
from backend.shared.llm.groq_client import GroqClientError
from backend.shared.llm.gemini_client import GeminiClientError
from backend.guardrails.result_protection import missing_values_note
from backend.guardrails.topic_control import TopicGuard
from backend.schemas.chat import ChatMessageRequest
from backend.modules.assessment.public import assess
from backend.core.http.errors import PredictionNotFoundError
from backend.services.chat_service import ChatService
from backend.services.covid_symptom_screening_service import public_screening_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


async def _answering_follow_up(database, request: ChatMessageRequest) -> bool:
    """True while the user's latest result is still asking its fixed follow-up questions.

    Those yes/no questions are scored by fixed rules, so ChatService handles them;
    every other message goes to the agent.
    """
    if request.prediction_id is None:
        return False
    prediction = await PredictionRepository(database).find_by_application_id(
        "prediction_id", request.prediction_id
    )
    if prediction is None or prediction.get("conversation_id") != request.conversation_id:
        raise PredictionNotFoundError()
    return assess(prediction)["level"] == "questions"


async def reply_to_message(database, request: ChatMessageRequest) -> dict:
    """Pass one chat message through the guardrails to the service that answers it.

    1. topic_control: an off-topic or mixed message gets a fixed, polite reply.
    2. Answers to the fixed follow-up questions go to ChatService (scored by rules).
    3. Everything else goes to the agent.
    """
    answering = await _answering_follow_up(database, request)
    decision = await TopicGuard(database).check(request.message, request.conversation_id)
    if decision.blocked:
        logger.info("Declined a %s chat message (%s)", decision.category, decision.reason)
        return await ChatService(database=database).record_fixed_reply(
            request.message,
            decision.reply,
            request.conversation_id,
            request.prediction_id,
        )
    if answering:
        service = ChatService(database=database)
    else:
        from backend.services.agent_service import AgentService

        service = AgentService(database)
    return await service.send_message(
        request.message,
        request.conversation_id,
        request.prediction_id,
    )


@router.post("/message")
async def send_message(request: ChatMessageRequest, http_request: Request):
    database = getattr(http_request.app.state, "mongodb_database", None)
    if database is None:
        return api_error(
            503,
            "MONGODB_NOT_CONFIGURED",
            "Chat storage is unavailable because MONGODB_URI is not configured.",
        )
    try:
        result = await reply_to_message(database, request)
    except PredictionNotFoundError:
        return api_error(404, "NOT_FOUND", "Prediction not found for this conversation.")
    except (GroqClientError, GeminiClientError) as exc:
        return api_error(exc.status_code, exc.api_code, exc.public_message)
    return {"data": result}


@router.get("/history")
async def chat_history(conversation_id: str, http_request: Request):
    database = getattr(http_request.app.state, "mongodb_database", None)
    if database is None:
        return api_error(
            503,
            "MONGODB_NOT_CONFIGURED",
            "Chat storage is unavailable because MONGODB_URI is not configured.",
        )
    conversations = ConversationRepository(database)
    conversation = await conversations.find_by_application_id(
        "conversation_id", conversation_id
    )
    if conversation is None:
        return api_error(404, "NOT_FOUND", "Conversation not found.")
    messages = await MessageRepository(database).list_for_conversation(conversation_id)
    normalized = [
        {
            "message_id": item["message_id"],
            "role": item["role"],
            "message": item["content"],
            "message_type": item.get("message_type", "text"),
            "prediction_id": item.get("prediction_id"),
            "created_at": item["created_at"],
        }
        for item in messages
    ]
    return {"data": {"conversation_id": conversation_id, "messages": normalized}}


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: str, http_request: Request):
    database = getattr(http_request.app.state, "mongodb_database", None)
    if database is None:
        return api_error(
            503,
            "MONGODB_NOT_CONFIGURED",
            "Chat storage is unavailable because MONGODB_URI is not configured.",
        )
    conversations = ConversationRepository(database)
    conversation = await conversations.find_by_application_id(
        "conversation_id", conversation_id
    )
    if conversation is None:
        return api_error(404, "NOT_FOUND", "Conversation not found.")
    messages = await MessageRepository(database).list_for_conversation(conversation_id)
    predictions = await PredictionRepository(database).list_for_conversation(conversation_id)
    normalized_messages = [
        {
            "message_id": item["message_id"],
            "role": item["role"],
            "message": item["content"],
            "message_type": item.get("message_type", "text"),
            "prediction_id": item.get("prediction_id"),
            "created_at": item["created_at"],
        }
        for item in messages
    ]
    normalized_predictions = [
        {
            "prediction_id": item["prediction_id"],
            "conversation_id": item.get("conversation_id"),
            "model_type": item["input_type"],
            "prediction": item["prediction"],
            "confidence": item.get("confidence"),
            "guidance": item.get("guidance"),
            "assessment": assess(item),
            "missing_fields": item.get("missing_fields") or [],
            "missing_values_note": missing_values_note(item),
            "created_at": item["created_at"],
        }
        for item in predictions
    ]
    return {
        "data": {
            "conversation_id": conversation_id,
            "created_at": conversation["created_at"],
            "messages": normalized_messages,
            "predictions": normalized_predictions,
            "covid_symptom_screening": public_screening_state(
                conversation.get("covid_symptom_screening")
            ),
        }
    }


@router.delete("/{conversation_id}")
async def delete_conversation(conversation_id: str, http_request: Request):
    database = getattr(http_request.app.state, "mongodb_database", None)
    if database is None:
        return api_error(
            503,
            "MONGODB_NOT_CONFIGURED",
            "Chat storage is unavailable because MONGODB_URI is not configured.",
        )
    conversations = ConversationRepository(database)
    deleted = await conversations.delete_by_application_id(
        "conversation_id", conversation_id
    )
    if not deleted:
        return api_error(404, "NOT_FOUND", "Conversation not found.")
    await MessageRepository(database).delete_for_conversation(conversation_id)
    await PredictionRepository(database).delete_for_conversation(conversation_id)
    await UploadedCovidXrayRepository(database).delete_for_conversation(conversation_id)
    await UploadedTestReportRepository(database).delete_for_conversation(conversation_id)
    return {"data": {"conversation_id": conversation_id, "deleted": True}}
