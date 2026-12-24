import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.chat import chat_history, send_message
from backend.core.settings import get_settings
from backend.shared.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
    GeminiConfigurationError,
    GeminiMalformedResponseError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from backend.guardrails.topic_control import ALLOWED, TopicDecision
from backend.schemas.chat import ChatMessageRequest
from backend.services.chat_service import ChatService


class FakeGeminiClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate_content(
        self, prompt: str, system_instruction: str
    ) -> str:
        self.calls.append((prompt, system_instruction))
        return "Here is a careful explanation."


class ChatServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_persists_messages_and_sends_only_relevant_prediction_context(self) -> None:
        conversation_id = "conv_1"
        conversation_repository = MagicMock()
        conversation_repository.find_by_application_id = AsyncMock(
            return_value={"conversation_id": conversation_id}
        )
        conversation_repository.touch = AsyncMock()

        history = [
            {"role": "user", "content": f"Earlier message {index}"}
            for index in range(12)
        ]
        message_repository = MagicMock()
        message_repository.list_for_conversation = AsyncMock(return_value=history)
        message_repository.insert = AsyncMock()

        prediction_repository = MagicMock()
        prediction_repository.find_by_application_id = AsyncMock(
            return_value={
                "prediction_id": "pred_1",
                "conversation_id": conversation_id,
                "prediction": "Positive",
                "guidance": "Consult a qualified healthcare professional.",
                "confidence": 0.95,
                "raw_model_output": {"restricted": True},
            }
        )
        gemini = FakeGeminiClient()

        with (
            patch(
                "backend.services.chat_service.ConversationRepository",
                return_value=conversation_repository,
            ),
            patch(
                "backend.services.chat_service.MessageRepository",
                return_value=message_repository,
            ),
            patch(
                "backend.services.chat_service.PredictionRepository",
                return_value=prediction_repository,
            ),
            patch(
                "backend.services.chat_service.UploadedTestReportRepository",
                return_value=MagicMock(list_for_conversation=AsyncMock(return_value=[])),
            ),
        ):
            service = ChatService(database=object(), gemini_client=gemini)
            result = await service.send_message(
                "Please explain my result.",
                conversation_id=conversation_id,
                prediction_id="pred_1",
            )

        self.assertEqual(result["role"], "assistant")
        self.assertEqual(result["message"], "Here is a careful explanation.")
        self.assertEqual(message_repository.insert.await_count, 2)
        saved_messages = [
            call.args[0] for call in message_repository.insert.await_args_list
        ]
        self.assertEqual(saved_messages[0]["role"], "user")
        self.assertEqual(saved_messages[0]["content"], "Please explain my result.")
        self.assertEqual(saved_messages[1]["role"], "assistant")

        prompt, system_instruction = gemini.calls[0]
        context = json.loads(prompt)
        self.assertEqual(
            context["recorded_prediction"],
            {
                "prediction": "Positive",
                "guidance": "Consult a qualified healthcare professional.",
            },
        )
        self.assertEqual(len(context["conversation_history"]), 10)
        self.assertEqual(
            context["conversation_history"][0]["message"], "Earlier message 2"
        )
        self.assertNotIn("confidence", prompt)
        self.assertNotIn("raw_model_output", prompt)
        self.assertIn("Do not diagnose", system_instruction)

    async def test_rejects_prediction_from_another_conversation(self) -> None:
        conversation_repository = MagicMock()
        conversation_repository.find_by_application_id = AsyncMock(
            return_value={"conversation_id": "conv_1"}
        )
        message_repository = MagicMock()
        message_repository.list_for_conversation = AsyncMock(return_value=[])
        message_repository.insert = AsyncMock()
        prediction_repository = MagicMock()
        prediction_repository.find_by_application_id = AsyncMock(
            return_value={
                "prediction_id": "pred_other",
                "conversation_id": "conv_2",
                "prediction": "Positive",
                "guidance": "Private prediction context.",
            }
        )
        gemini = FakeGeminiClient()

        with (
            patch(
                "backend.services.chat_service.ConversationRepository",
                return_value=conversation_repository,
            ),
            patch(
                "backend.services.chat_service.MessageRepository",
                return_value=message_repository,
            ),
            patch(
                "backend.services.chat_service.PredictionRepository",
                return_value=prediction_repository,
            ),
            patch(
                "backend.services.chat_service.UploadedTestReportRepository",
                return_value=MagicMock(list_for_conversation=AsyncMock(return_value=[])),
            ),
        ):
            service = ChatService(database=object(), gemini_client=gemini)
            with self.assertRaises(ValueError):
                await service.send_message(
                    "Explain that result.",
                    conversation_id="conv_1",
                    prediction_id="pred_other",
                )

        message_repository.insert.assert_not_awaited()
        self.assertEqual(gemini.calls, [])


class FakeProviderError(Exception):
    def __init__(self, code: int) -> None:
        self.code = code


class FakeModels:
    def __init__(self, response: object = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeSDKClient:
    def __init__(self, models: FakeModels) -> None:
        self.models = models


class GeminiClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_text_from_successful_provider_response(self) -> None:
        models = FakeModels(response=MagicMock(text="  Safe explanation.  "))
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
            provider_error_types=(FakeProviderError,),
        )

        result = await client.generate_content("prompt", "safety rules")

        self.assertEqual(result, "Safe explanation.")
        self.assertEqual(models.calls[0]["model"], "test-model")
        self.assertEqual(models.calls[0]["contents"], "prompt")
        self.assertEqual(
            models.calls[0]["config"], {"system_instruction": "safety rules"}
        )

    async def test_uses_google_sdk_client_and_timeout_configuration(self) -> None:
        sdk_client = MagicMock()
        sdk_client.__enter__.return_value = sdk_client
        sdk_client.models.generate_content.return_value = MagicMock(
            text="Provider response."
        )
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            timeout_ms=1234,
        )

        with patch("google.genai.Client", return_value=sdk_client) as factory:
            result = await client.generate_content("prompt", "safety rules")

        self.assertEqual(result, "Provider response.")
        self.assertEqual(factory.call_args.kwargs["api_key"], "test-key")
        self.assertEqual(factory.call_args.kwargs["http_options"].timeout, 1234)
        sdk_client.models.generate_content.assert_called_once_with(
            model="test-model",
            contents="prompt",
            config={"system_instruction": "safety rules"},
        )

    async def test_rejects_missing_api_key(self) -> None:
        models = FakeModels(response=MagicMock(text="unused"))
        client = GeminiClient(
            api_key=None,
            model="test-model",
            sdk_client=FakeSDKClient(models),
        )

        with self.assertRaises(GeminiConfigurationError):
            await client.generate_content("prompt", "safety rules")
        self.assertEqual(models.calls, [])

    def test_rejects_nonpositive_timeout_configuration(self) -> None:
        with self.assertRaises(GeminiConfigurationError):
            GeminiClient(api_key="test-key", model="test-model", timeout_ms=0)

    async def test_maps_provider_timeout(self) -> None:
        models = FakeModels(error=TimeoutError())
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
        )

        with self.assertRaises(GeminiTimeoutError):
            await client.generate_content("prompt", "safety rules")

    async def test_maps_provider_gateway_timeout_to_timeout_error(self) -> None:
        models = FakeModels(error=FakeProviderError(504))
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
            provider_error_types=(FakeProviderError,),
        )

        with self.assertRaises(GeminiTimeoutError):
            await client.generate_content("prompt", "safety rules")

    async def test_maps_provider_failure_without_leaking_provider_details(self) -> None:
        from google.genai.errors import APIError

        models = FakeModels(
            error=APIError(503, {"message": "provider-secret-detail"})
        )
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
            provider_error_types=(APIError,),
        )

        with self.assertRaises(GeminiUnavailableError) as raised:
            await client.generate_content("prompt", "safety rules")
        self.assertNotIn("test-key", str(raised.exception))
        self.assertNotIn("provider-secret-detail", str(raised.exception))

    async def test_rejects_malformed_provider_response(self) -> None:
        models = FakeModels(response=MagicMock(text="  "))
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
        )

        with self.assertRaises(GeminiMalformedResponseError):
            await client.generate_content("prompt", "safety rules")

    async def test_maps_non_retryable_provider_error_to_safe_error(self) -> None:
        models = FakeModels(error=FakeProviderError(400))
        client = GeminiClient(
            api_key="test-key",
            model="test-model",
            sdk_client=FakeSDKClient(models),
            provider_error_types=(FakeProviderError,),
        )

        with self.assertRaises(GeminiClientError) as raised:
            await client.generate_content("prompt", "safety rules")
        self.assertNotIsInstance(raised.exception, GeminiUnavailableError)
        self.assertNotIn("400", str(raised.exception))


class GeminiSettingsTests(unittest.TestCase):
    def test_reads_api_key_model_and_timeout_from_environment(self) -> None:
        get_settings.cache_clear()
        try:
            with patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "unit-test-key",
                    "GEMINI_MODEL": "unit-test-model",
                    "GEMINI_TIMEOUT_MS": "7500",
                },
                clear=True,
            ), patch("backend.core.settings.load_dotenv"):
                settings = get_settings()
        finally:
            get_settings.cache_clear()

        self.assertEqual(settings.gemini_api_key, "unit-test-key")
        self.assertEqual(settings.gemini_model, "unit-test-model")
        self.assertEqual(settings.gemini_timeout_ms, 7500)


class ChatAPITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Routing is tested here; the topic check is tested in test_guardrails.py.
        allow_all = MagicMock()
        allow_all.check = AsyncMock(return_value=TopicDecision(ALLOWED, "test"))
        patcher = patch("backend.chat.TopicGuard", return_value=allow_all)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_history_returns_messages_in_repository_order(self) -> None:
        database = object()
        request = MagicMock()
        request.app.state.mongodb_database = database
        conversation_repository = MagicMock()
        conversation_repository.find_by_application_id = AsyncMock(
            return_value={"conversation_id": "conv_1"}
        )
        message_repository = MagicMock()
        message_repository.list_for_conversation = AsyncMock(
            return_value=[
                {
                    "message_id": "msg_1",
                    "role": "user",
                    "content": "Question",
                    "created_at": "2026-01-01T00:00:00Z",
                },
                {
                    "message_id": "msg_2",
                    "role": "assistant",
                    "content": "Answer",
                    "created_at": "2026-01-01T00:00:01Z",
                },
            ]
        )

        with (
            patch(
                "backend.chat.ConversationRepository",
                return_value=conversation_repository,
            ),
            patch(
                "backend.chat.MessageRepository",
                return_value=message_repository,
            ),
        ):
            result = await chat_history("conv_1", request)

        self.assertEqual(result["data"]["conversation_id"], "conv_1")
        self.assertEqual(
            [message["message_id"] for message in result["data"]["messages"]],
            ["msg_1", "msg_2"],
        )

    async def test_gemini_timeout_returns_safe_504_error(self) -> None:
        request = MagicMock()
        request.app.state.mongodb_database = object()
        service = MagicMock()
        service.send_message = AsyncMock(side_effect=GeminiTimeoutError())

        with patch(
            "backend.services.agent_service.AgentService", return_value=service
        ):
            response = await send_message(
                ChatMessageRequest(message="Explain this result."),
                request,
            )

        self.assertEqual(response.status_code, 504)
        body = json.loads(response.body)
        self.assertEqual(body["error"]["code"], "UPSTREAM_TIMEOUT")
        self.assertNotIn("provider", body["error"]["message"].lower())

    async def test_message_without_a_result_is_answered_by_the_agent(self) -> None:
        request = MagicMock()
        request.app.state.mongodb_database = object()
        agent = MagicMock()
        agent.send_message = AsyncMock(return_value={"message": "Hi, what is your sex and age?"})

        with patch(
            "backend.services.agent_service.AgentService", return_value=agent
        ):
            result = await send_message(ChatMessageRequest(message="Hi"), request)

        self.assertEqual(result["data"]["message"], "Hi, what is your sex and age?")
        agent.send_message.assert_awaited_once_with("Hi", None, None)

    async def test_question_about_a_finished_result_is_answered_by_the_agent(self) -> None:
        request = MagicMock()
        request.app.state.mongodb_database = object()
        agent = MagicMock()
        agent.send_message = AsyncMock(return_value={"message": "No signs found."})
        predictions = MagicMock()
        predictions.find_by_application_id = AsyncMock(
            return_value={"prediction_id": "pred_1", "conversation_id": "conv_1",
                          "prediction": "negative", "confidence": 0.8}
        )

        with (
            patch(
                "backend.services.agent_service.AgentService", return_value=agent
            ),
            patch("backend.chat.PredictionRepository", return_value=predictions),
        ):
            await send_message(
                ChatMessageRequest(
                    message="Explain", conversation_id="conv_1", prediction_id="pred_1"
                ),
                request,
            )

        agent.send_message.assert_awaited_once_with("Explain", "conv_1", "pred_1")

    async def test_answers_to_follow_up_questions_still_go_to_the_chat_service(self) -> None:
        request = MagicMock()
        request.app.state.mongodb_database = object()
        chat = MagicMock()
        chat.send_message = AsyncMock(return_value={"message": "Thank you."})
        predictions = MagicMock()
        predictions.find_by_application_id = AsyncMock(
            return_value={"prediction_id": "pred_1", "conversation_id": "conv_1",
                          "prediction": "covid", "confidence": 0.6}
        )

        with (
            patch("backend.chat.ChatService", return_value=chat),
            patch("backend.chat.PredictionRepository", return_value=predictions),
        ):
            await send_message(
                ChatMessageRequest(
                    message="yes", conversation_id="conv_1", prediction_id="pred_1"
                ),
                request,
            )

        chat.send_message.assert_awaited_once_with("yes", "conv_1", "pred_1")


if __name__ == "__main__":
    unittest.main()
