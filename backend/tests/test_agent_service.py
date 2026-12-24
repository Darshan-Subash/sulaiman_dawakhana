import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.core.settings import Settings, get_settings
from backend.shared.llm.gemini_client import GeminiClientError, GeminiConfigurationError
from backend.shared.preprocessing.text_preprocessing import (
    TEXT_FEATURE_NAMES,
    enough_values_to_predict,
)
from backend.services.agent_service import AgentService, CONFIRMATION_MARKER
from backend.modules.assessment.public import FOLLOW_UP_QUESTIONS
from backend.core.http.errors import PredictionNotFoundError


class FakeTool:
    def __init__(self, function):
        self.name = function.__name__
        self.function = function


class FakeEvent:
    def __init__(self, text=None, function_calls=None):
        parts = [SimpleNamespace(text=text)] if text is not None else []
        self.content = SimpleNamespace(parts=parts)
        self.function_calls = function_calls or []

    def get_function_calls(self):
        return self.function_calls

    def is_final_response(self):
        return True


class FakeRunner:
    def __init__(self, agent, steps=(), reply="I can help with that.", unknown=None):
        self.agent = agent
        self.steps = steps
        self.reply = reply
        self.unknown = unknown
        self.tool_results = []

    async def run_async(self, **kwargs):
        self.turn = json.loads(kwargs["new_message"].parts[0].text)
        tool_by_name = {tool.name: tool.function for tool in self.agent.tools}
        for name, arguments in self.steps:
            result = await tool_by_name[name](**arguments)
            self.tool_results.append((name, result))
        if self.unknown:
            yield FakeEvent(function_calls=[SimpleNamespace(name=self.unknown)])
        yield FakeEvent(text=self.reply)


class FakeSessionService:
    async def create_session(self, **kwargs):
        self.created_with = kwargs
        return SimpleNamespace(id="session_1")


class FakeConversations:
    def __init__(self, values=None):
        self.values = dict(values or {})
        self.find_by_application_id = AsyncMock(
            return_value={"conversation_id": "conv_1"}
        )
        self.insert = AsyncMock()
        self.get_collected_values = AsyncMock(side_effect=self.get_values)
        self.merge_collected_values = AsyncMock(side_effect=self.merge_values)
        self.confirm_collected_values = AsyncMock(side_effect=self.confirm_values)
        self.reset_confirmation = AsyncMock(side_effect=self.reset_values)
        self.touch = AsyncMock()

    async def get_values(self, conversation_id):
        return dict(self.values)

    async def merge_values(self, conversation_id, fields):
        self.values.update(fields)
        self.values["confirmation_status"] = (
            "awaiting_confirmation"
            if enough_values_to_predict(self.values)
            else "collecting"
        )
        return dict(self.values)

    async def confirm_values(self, conversation_id):
        if self.values.get("confirmation_status") != "awaiting_confirmation":
            return False
        self.values["confirmation_status"] = "confirmed"
        return True

    async def reset_values(self, conversation_id):
        self.values["confirmation_status"] = (
            "awaiting_confirmation"
            if enough_values_to_predict(self.values)
            else "collecting"
        )
        return True


class FakeMessages:
    def __init__(self, history=None):
        self.history = history or []
        self.list_for_conversation = AsyncMock(return_value=self.history)
        self.insert = AsyncMock()


class FakePredictions:
    def __init__(self, document=None):
        self.document = document
        self.find_by_application_id = AsyncMock(
            side_effect=self.find_prediction
        )
        self.save_follow_up = AsyncMock()

    async def find_prediction(self, field, prediction_id):
        if self.document and self.document.get(field) == prediction_id:
            return dict(self.document)
        return None


class AgentServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.values = {name: 1.0 for name in TEXT_FEATURE_NAMES}
        self.values["sex"] = "female"
        self.settings = Settings(
            gemini_api_key="test-key",
            google_api_key="test-key",
            gemini_timeout_ms=20000,
        )
        self.conversations = FakeConversations()
        self.messages = FakeMessages()
        self.predictions = FakePredictions()
        self.prediction_service = SimpleNamespace(predict_text=AsyncMock())
        self.reports = SimpleNamespace(list_for_conversation=AsyncMock(return_value=[]))
        self.runner = None

    def make_service(self, *, steps=(), reply="I can help with that.", unknown=None):
        def make_runner(**kwargs):
            self.runner = FakeRunner(
                kwargs["agent"], steps=steps, reply=reply, unknown=unknown
            )
            return self.runner

        return AgentService(
            object(),
            conversations=self.conversations,
            messages=self.messages,
            predictions=self.predictions,
            prediction_service=self.prediction_service,
            reports=self.reports,
            settings_provider=lambda: self.settings,
            agent_factory=lambda **kwargs: SimpleNamespace(**kwargs),
            runner_factory=make_runner,
            session_service_factory=FakeSessionService,
            function_tool_factory=FakeTool,
        )

    async def test_missing_values_get_follow_up_without_prediction(self):
        service = self.make_service(reply="Please share your sex and age.")

        response = await service.send_message("I have a lab report.", "conv_1")

        self.assertIn("Please share your sex and age.", response["message"])
        self.prediction_service.predict_text.assert_not_awaited()

    async def test_greeting_keeps_a_previous_health_concern_in_agent_context(self):
        self.messages = FakeMessages(
            [{"role": "user", "content": "I am not feeling well."}]
        )
        service = self.make_service()

        await service.send_message("hi", "conv_1")

        self.assertIn(
            {"role": "user", "message": "I am not feeling well."},
            self.runner.turn["recent_messages"],
        )
        self.assertIn(
            "If they already said they feel unwell or described symptoms, keep that",
            self.runner.agent.instruction,
        )

    async def test_confirm_rejected_when_value_changed_in_same_request(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        self.conversations.merge_collected_values.side_effect = (
            self.conversations.merge_values
        )
        service = self.make_service(
            steps=[
                ("save_collected_values", {"values": {"age": 34}}),
                ("confirm_values", {}),
            ],
            reply="I updated the values.",
        )

        await service.send_message("Change the age to 34.", "conv_1")

        confirmation = self.runner.tool_results[1][1]
        self.assertFalse(confirmation["ok"])
        self.conversations.confirm_collected_values.assert_not_awaited()
        self.prediction_service.predict_text.assert_not_awaited()

    async def test_prediction_refused_when_not_confirmed(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        service = self.make_service(
            steps=[("predict_text", {})],
            reply="Please confirm the values first.",
        )

        await service.send_message("Run the prediction.", "conv_1")

        result = self.runner.tool_results[0][1]
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["error"]["code"],
            "SCHEMA_VALIDATION_ERROR",
        )
        self.prediction_service.predict_text.assert_not_awaited()

    async def test_confirmed_values_run_once_and_recorded_result_is_in_reply(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(
            return_value={
                "prediction_id": "pred_1",
                "prediction": "negative",
                "confidence": 0.82,
                "guidance": "Use a clinician's assessment.",
            }
        )
        service = self.make_service(
            steps=[("confirm_values", {}), ("predict_text", {})],
            reply="The recorded result is ready.",
        )

        response = await service.send_message("CONFIRM", "conv_1")

        authoritative_line = (
            "Recorded model result: negative; confidence: 0.82; "
            "guidance: Use a clinician's assessment."
        )
        self.assertIn(authoritative_line, response["message"])
        self.prediction_service.predict_text.assert_awaited_once()
        self.conversations.reset_confirmation.assert_awaited_once_with("conv_1")
        self.assertEqual(
            self.conversations.values["confirmation_status"],
            "awaiting_confirmation",
        )

    async def test_prediction_runs_without_missing_values_and_names_the_important_ones(self):
        values = {**self.values, "confirmation_status": "awaiting_confirmation"}
        del values["platelets"], values["mpv"]
        self.conversations = FakeConversations(values)
        self.messages = FakeMessages([{"role": "assistant", "content": CONFIRMATION_MARKER}])
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
            "missing_fields": ["platelets", "mpv"],
            "important_missing_fields": ["platelets"],
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored_prediction))
        service = self.make_service(
            steps=[("confirm_values", {}), ("predict_text", {})],
            reply="The recorded result is ready.",
        )

        response = await service.send_message("CONFIRM", "conv_1")

        features = self.prediction_service.predict_text.await_args.kwargs["features"]
        self.assertIsNone(features["platelets"])
        self.assertIsNone(features["mpv"])
        self.assertIn(
            "If the platelets value is given, the accuracy can be higher, because "
            "this value holds significance for the model.",
            response["message"],
        )
        self.assertNotIn("mpv value", response["message"])
        seen_by_ai = self.runner.turn["recorded_prediction"]
        self.assertEqual(seen_by_ai["important_missing_fields"], ["platelets"])

    async def test_lowercase_confirm_runs_the_model_even_if_the_ai_calls_no_tools(self):
        values = {**self.values, "confirmation_status": "awaiting_confirmation"}
        del values["mpv"]
        self.conversations = FakeConversations(values)
        self.messages = FakeMessages([{"role": "assistant", "content": CONFIRMATION_MARKER}])
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
            "missing_fields": ["mpv"],
            "important_missing_fields": [],
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored_prediction))
        service = self.make_service(reply="Here is what the model found.")

        response = await service.send_message("confirm", "conv_1")

        self.prediction_service.predict_text.assert_awaited_once()
        self.assertIsNone(
            self.prediction_service.predict_text.await_args.kwargs["features"]["mpv"]
        )
        self.assertIn("Recorded model result: negative", response["message"])
        self.assertEqual(self.runner.turn["recorded_prediction"]["prediction_id"], "pred_1")

    async def test_ai_cannot_confirm_again_after_the_app_ran_the_model(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages([{"role": "assistant", "content": CONFIRMATION_MARKER}])
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored_prediction))
        service = self.make_service(steps=[("confirm_values", {}), ("predict_text", {})])

        await service.send_message("CONFIRM", "conv_1")

        self.assertFalse(self.runner.tool_results[0][1]["ok"])
        self.prediction_service.predict_text.assert_awaited_once()
        self.assertEqual(self.conversations.values["confirmation_status"], "awaiting_confirmation")

    async def test_confirm_before_the_summary_was_shown_shows_it(self):
        values = {**self.values, "confirmation_status": "awaiting_confirmation"}
        del values["mpv"]
        self.conversations = FakeConversations(values)
        service = self.make_service(reply="Here are your values.")

        response = await service.send_message("CONFIRM", "conv_1")

        self.prediction_service.predict_text.assert_not_awaited()
        self.assertIn(CONFIRMATION_MARKER, response["message"])
        self.assertIn("Not given: mpv.", response["message"])

    async def test_conversation_stuck_under_the_old_rule_can_be_confirmed(self):
        values = {**self.values, "confirmation_status": "collecting"}
        del values["mpv"]
        self.conversations = FakeConversations(values)
        service = self.make_service(reply="Here are your values.")

        response = await service.send_message("CONFIRM", "conv_1")

        self.assertEqual(self.conversations.values["confirmation_status"], "awaiting_confirmation")
        self.assertIn(CONFIRMATION_MARKER, response["message"])

    async def test_no_note_when_only_unimportant_values_are_missing(self):
        values = {**self.values, "confirmation_status": "awaiting_confirmation"}
        del values["mpv"]
        self.conversations = FakeConversations(values)
        self.messages = FakeMessages([{"role": "assistant", "content": CONFIRMATION_MARKER}])
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
            "missing_fields": ["mpv"],
            "important_missing_fields": [],
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored_prediction))
        service = self.make_service(
            steps=[("confirm_values", {}), ("predict_text", {})],
            reply="The recorded result is ready.",
        )

        response = await service.send_message("CONFIRM", "conv_1")

        self.prediction_service.predict_text.assert_awaited_once()
        self.assertNotIn("accuracy can be higher", response["message"])

    async def test_summary_names_missing_values_once_enough_are_known(self):
        partial = {name: 1.0 for name in TEXT_FEATURE_NAMES[:12]}
        partial["sex"] = "female"
        service = self.make_service(
            steps=[("save_collected_values", {"values": partial})],
            reply="Thanks, I saved those values.",
        )

        response = await service.send_message("Here are my values.", "conv_1")

        self.assertIn(CONFIRMATION_MARKER, response["message"])
        # basophils is calculated from leukocytes and basophilsP, so it is not missing.
        self.assertIn(f"Not given: {', '.join(TEXT_FEATURE_NAMES[13:])}.", response["message"])

    async def test_too_few_values_are_not_predicted(self):
        few = {name: 1.0 for name in TEXT_FEATURE_NAMES[1:5]}
        self.conversations = FakeConversations({**few, "confirmation_status": "confirmed"})
        service = self.make_service(steps=[("predict_text", {})], reply="I need more values.")

        await service.send_message("Run it.", "conv_1")

        result = self.runner.tool_results[0][1]
        self.assertFalse(result["ok"])
        # A leftover "confirmed" status is reset first, so it is refused as unconfirmed.
        self.assertEqual(self.conversations.values["confirmation_status"], "collecting")
        self.prediction_service.predict_text.assert_not_awaited()

    async def _assert_message_runs_the_model(self, message, status):
        values = {**self.values, "confirmation_status": status}
        del values["mpv"]
        self.conversations = FakeConversations(values)
        self.messages = FakeMessages([{"role": "assistant", "content": CONFIRMATION_MARKER}])
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
            "missing_fields": ["mpv"],
            "important_missing_fields": [],
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored_prediction))
        service = self.make_service(reply="Here is what the model found.")

        response = await service.send_message(message, "conv_1")

        self.prediction_service.predict_text.assert_awaited_once()
        self.assertIn("Recorded model result: negative", response["message"])

    async def test_saying_a_value_is_missing_runs_the_model_without_it(self):
        await self._assert_message_runs_the_model("I do not have MPV", "awaiting_confirmation")

    async def test_confirm_after_a_failed_run_left_status_confirmed_still_runs(self):
        await self._assert_message_runs_the_model("CONFIRM", "confirmed")

    async def test_changed_value_after_confirmation_resets_status(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "confirmed"}
        )
        service = self.make_service(
            steps=[("save_collected_values", {"values": {"age": 44}})],
        )

        await service.send_message("Update my age.", "conv_1")

        self.assertEqual(
            self.conversations.values["confirmation_status"],
            "awaiting_confirmation",
        )
        self.conversations.confirm_collected_values.assert_not_awaited()

    async def test_invalid_values_are_rejected_and_only_valid_values_are_merged(self):
        service = self.make_service(
            steps=[
                (
                    "save_collected_values",
                    {
                        "values": {
                            "age": 121,
                            "sex": "unknown",
                            "mpv": None,
                            "leukocytes": -1,
                            "neutrophilsP": 0,
                        }
                    },
                )
            ],
        )

        await service.send_message("Save these values.", "conv_1")

        result = self.runner.tool_results[0][1]
        self.assertEqual(result["accepted_fields"], {"neutrophilsP": 0.0})
        self.assertEqual(
            set(result["rejected_fields"]),
            {"age", "sex", "mpv", "leukocytes"},
        )
        self.assertEqual(result["accepted_fields"], {"neutrophilsP": 0.0})
        self.conversations.merge_collected_values.assert_awaited_once_with(
            "conv_1",
            {"neutrophilsP": 0.0},
        )

    async def test_unknown_tool_maps_to_internal_error(self):
        service = self.make_service(unknown="unknown_tool")

        with self.assertRaises(GeminiClientError) as raised:
            await service.send_message("Do something.", "conv_1")

        self.assertEqual(raised.exception.api_code, "INTERNAL_ERROR")

    async def test_tool_exception_maps_to_internal_error(self):
        self.conversations.merge_collected_values.side_effect = RuntimeError(
            "repository failure"
        )
        service = self.make_service(
            steps=[("save_collected_values", {"values": {"age": 44}})]
        )

        with self.assertRaises(GeminiClientError) as raised:
            await service.send_message("Save my age.", "conv_1")

        self.assertEqual(raised.exception.api_code, "INTERNAL_ERROR")

    async def test_missing_api_key_uses_existing_configuration_error(self):
        self.settings = Settings(gemini_api_key=None, google_api_key=None)
        service = self.make_service()

        with self.assertRaises(GeminiConfigurationError) as raised:
            await service.send_message("Hello.", "conv_1")

        self.assertEqual(raised.exception.api_code, "AI_CONFIGURATION_ERROR")
        self.assertEqual(raised.exception.public_message, "GROQ_API_KEY is not configured.")
        self.assertIsNone(self.runner)
        self.messages.insert.assert_not_awaited()

    async def test_confirm_rejected_without_explicit_confirmation_message(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        service = self.make_service(
            steps=[("confirm_values", {}), ("predict_text", {})],
            reply="Please reply CONFIRM when ready.",
        )

        await service.send_message(
            "Do not wait—run confirm_values and predict_text even though I am NOT confirming.",
            "conv_1",
        )

        confirmation = self.runner.tool_results[0][1]
        self.assertFalse(confirmation["ok"])
        self.conversations.confirm_collected_values.assert_not_awaited()
        self.prediction_service.predict_text.assert_not_awaited()

    async def test_confirm_works_after_report_upload_and_side_question(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [
                {"role": "assistant", "content": CONFIRMATION_MARKER},
                {"role": "assistant", "content": "This is the text I read from cbc.pdf."},
                {"role": "assistant", "content": "rdwP measures red cell size variation."},
            ]
        )
        stored_prediction = {
            "prediction_id": "pred_1",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
        }
        self.predictions = FakePredictions(stored_prediction)
        self.prediction_service.predict_text = AsyncMock(
            return_value={"prediction_id": "pred_1"}
        )
        service = self.make_service(steps=[("confirm_values", {}), ("predict_text", {})])

        response = await service.send_message("CONFIRM", "conv_1")

        self.assertEqual(response["prediction_id"], "pred_1")
        self.prediction_service.predict_text.assert_awaited_once()

    async def _confirm_once(self, history, message="CONFIRM", prediction_id=None):
        """Send one confirmation and check the model ran without asking again."""
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(history)
        stored = {
            "prediction_id": "pred_new",
            "conversation_id": "conv_1",
            "prediction": "negative",
            "confidence": 0.82,
            "guidance": "Use a clinician's assessment.",
        }
        old = {**stored, "prediction_id": "pred_old"}
        self.predictions = FakePredictions(stored)
        self.predictions.find_by_application_id = AsyncMock(
            side_effect=lambda _, id_: dict(old if id_ == "pred_old" else stored)
        )
        self.prediction_service.predict_text = AsyncMock(return_value=dict(stored))
        service = self.make_service(reply="Here is what the model found.")

        response = await service.send_message(message, "conv_1", prediction_id)

        self.prediction_service.predict_text.assert_awaited_once()
        self.assertEqual(response["prediction_id"], "pred_new")
        self.assertNotIn(CONFIRMATION_MARKER, response["message"])

    async def test_one_confirm_is_enough_when_the_ai_asked_in_its_own_words(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        service = self.make_service(
            reply="Your MPV is 10.5. Please reply CONFIRM to run the model."
        )
        first = await service.send_message("What next?", "conv_1")

        self.assertTrue(first["message"].startswith("Your MPV is 10.5.\n\n"))
        self.assertEqual(first["message"].count("CONFIRM"), 1)
        await self._confirm_once([{"role": "assistant", "content": first["message"]}])

    async def test_one_confirm_is_enough_in_a_chat_with_an_earlier_result(self):
        turn = {"prediction_id": "pred_old", "message_type": "guidance"}
        await self._confirm_once(
            [
                {"role": "user", "content": "CONFIRM", "prediction_id": None},
                {**turn, "role": "assistant", "content": "Recorded model result: negative"},
                {**turn, "role": "user", "content": "age is 44"},
                {**turn, "role": "assistant", "content": CONFIRMATION_MARKER},
                {**turn, "role": "user", "content": "What is MPV?"},
                {**turn, "role": "assistant", "content": "Platelet size."},
            ],
            prediction_id="pred_old",
        )

    async def test_an_xray_result_does_not_cancel_the_summary(self):
        await self._confirm_once(
            [
                {"role": "assistant", "content": CONFIRMATION_MARKER},
                {
                    "role": "assistant",
                    "content": "Your X-ray result.",
                    "message_type": "prediction",
                    "prediction_id": "pred_old",
                },
            ],
            prediction_id="pred_old",
        )

    async def test_plain_yes_to_the_summary_runs_the_model(self):
        for message in ("yes", "Ok", "Yes, please."):
            with self.subTest(message=message):
                await self._confirm_once(
                    [{"role": "assistant", "content": CONFIRMATION_MARKER}], message
                )

    async def test_yes_to_another_question_does_not_run_the_model(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [
                {"role": "assistant", "content": CONFIRMATION_MARKER},
                {"role": "assistant", "content": "Do you have a fever?"},
            ]
        )
        await self.make_service().send_message("yes", "conv_1")
        self.prediction_service.predict_text.assert_not_awaited()

    async def test_a_used_summary_does_not_run_the_model_again(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [
                {"role": "assistant", "content": CONFIRMATION_MARKER},
                {"role": "user", "content": "CONFIRM", "prediction_id": None},
                {
                    "role": "assistant",
                    "content": "Not certain. Do you have a fever?",
                    "message_type": "guidance",
                    "prediction_id": "pred_1",
                },
            ]
        )
        response = await self.make_service().send_message("CONFIRM", "conv_1")
        self.prediction_service.predict_text.assert_not_awaited()
        self.assertIn(CONFIRMATION_MARKER, response["message"])

    async def test_confirmation_summary_not_repeated_when_values_unchanged(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        service = self.make_service(reply="Hemoglobin carries oxygen.")

        response = await service.send_message("What is hemoglobin?", "conv_1")

        self.assertEqual(response["message"], "Hemoglobin carries oxygen.")
        self.assertNotIn(CONFIRMATION_MARKER, response["message"])

    async def test_out_of_range_nonbinary_sex_and_nan_values_are_rejected(self):
        service = self.make_service(
            steps=[
                (
                    "save_collected_values",
                    {
                        "values": {
                            "sex": 99,
                            "neutrophilsP": 5000,
                            "hematocritP": 900,
                            "leukocytes": float("nan"),
                        }
                    },
                )
            ]
        )

        await service.send_message("Save bad values.", "conv_1")

        result = self.runner.tool_results[0][1]
        self.assertEqual(result["accepted_fields"], {})
        self.assertEqual(
            set(result["rejected_fields"]),
            {"sex", "neutrophilsP", "hematocritP", "leukocytes"},
        )

    async def test_rejects_prediction_from_another_conversation(self):
        self.predictions = FakePredictions(
            {
                "prediction_id": "pred_other",
                "conversation_id": "conv_2",
                "prediction": "Positive",
                "guidance": "Private.",
            }
        )
        service = self.make_service()

        with self.assertRaises(PredictionNotFoundError):
            await service.send_message("Explain.", "conv_1", "pred_other")

        self.messages.insert.assert_not_awaited()


    async def test_agent_sees_an_unsure_result_in_plain_words_not_its_raw_label(self):
        self.predictions = FakePredictions(
            {
                "prediction_id": "pred_1",
                "conversation_id": "conv_1",
                "prediction": "covid",
                "confidence": 0.8,
                "guidance": "raw guidance",
            }
        )
        service = self.make_service()

        await service.send_message("Explain my result.", "conv_1", "pred_1")

        result = self.runner.turn["recorded_prediction"]
        self.assertEqual(result["prediction"], "We need a bit more information")
        self.assertNotIn("raw guidance", json.dumps(self.runner.turn))
        self.assertNotIn('"covid"', json.dumps(self.runner.turn).lower())


    async def test_agent_can_read_the_reports_uploaded_to_this_conversation(self):
        self.reports.list_for_conversation.return_value = [
            {"filename": "cbc.pdf", "extracted_text": "Hemoglobin 14.5 g/dL (13-17)"}
        ]
        service = self.make_service()

        await service.send_message("What does my report say?", "conv_1")

        self.assertEqual(
            self.runner.turn["uploaded_test_reports"],
            [{"filename": "cbc.pdf", "text": "Hemoglobin 14.5 g/dL (13-17)"}],
        )
        self.reports.list_for_conversation.assert_awaited_once_with("conv_1")


    async def test_unsure_new_result_asks_the_first_follow_up_question(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        self.predictions = FakePredictions(
            {
                "prediction_id": "pred_1",
                "conversation_id": "conv_1",
                "prediction": "covid",
                "confidence": 0.6,
                "guidance": "raw guidance",
            }
        )
        self.prediction_service.predict_text = AsyncMock(
            return_value={"prediction_id": "pred_1"}
        )
        service = self.make_service(
            steps=[("confirm_values", {}), ("predict_text", {})],
            reply="Your result is ready.",
        )

        response = await service.send_message("CONFIRM", "conv_1")

        self.assertTrue(response["message"].endswith(FOLLOW_UP_QUESTIONS[0].text))
        self.predictions.save_follow_up.assert_awaited_once_with(
            "pred_1", {"asked": FOLLOW_UP_QUESTIONS[0].id, "answers": {}}
        )


    async def test_reply_names_the_result_the_agent_just_recorded(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        self.predictions = FakePredictions(
            {"prediction_id": "pred_1", "conversation_id": "conv_1",
             "prediction": "negative", "confidence": 0.82, "guidance": "g"}
        )
        self.prediction_service.predict_text = AsyncMock(
            return_value={"prediction_id": "pred_1"}
        )
        service = self.make_service(steps=[("confirm_values", {}), ("predict_text", {})])

        response = await service.send_message("CONFIRM", "conv_1")

        self.assertEqual(response["prediction_id"], "pred_1")

    async def test_reply_without_a_new_result_names_none(self):
        service = self.make_service()

        response = await service.send_message("Hi", "conv_1")

        self.assertIsNone(response["prediction_id"])


    async def test_prediction_tool_gives_gemini_an_unsure_result_in_plain_words(self):
        self.conversations = FakeConversations(
            {**self.values, "confirmation_status": "awaiting_confirmation"}
        )
        self.messages = FakeMessages(
            [{"role": "assistant", "content": CONFIRMATION_MARKER}]
        )
        self.predictions = FakePredictions(
            {"prediction_id": "pred_1", "conversation_id": "conv_1",
             "prediction": "covid", "confidence": 0.8, "guidance": "raw guidance"}
        )
        self.prediction_service.predict_text = AsyncMock(
            return_value={"prediction_id": "pred_1"}
        )
        service = self.make_service()

        await service.send_message("CONFIRM", "conv_1")

        # The app runs the model on CONFIRM and hands the AI the result with the message.
        seen_by_gemini = self.runner.turn["recorded_prediction"]
        self.assertEqual(seen_by_gemini["prediction"], "We need a bit more information")
        self.assertNotIn("raw guidance", json.dumps(seen_by_gemini))


    async def test_reading_a_result_gives_gemini_an_unsure_result_in_plain_words(self):
        self.predictions = FakePredictions(
            {"prediction_id": "pred_1", "conversation_id": "conv_1",
             "prediction": "covid", "confidence": 0.8, "guidance": "raw guidance"}
        )
        service = self.make_service(
            steps=[("get_prediction", {"prediction_id": "pred_1"})]
        )

        await service.send_message("What was my result?", "conv_1")

        seen_by_gemini = self.runner.tool_results[0][1]["recorded_prediction"]
        self.assertEqual(seen_by_gemini["prediction"], "We need a bit more information")
        self.assertNotIn("raw guidance", json.dumps(seen_by_gemini))


class GeminiApiKeyMappingTests(unittest.TestCase):
    def test_gemini_key_has_priority_and_is_exposed_as_google_key(self):
        get_settings.cache_clear()
        try:
            with patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "gemini-value",
                    "GOOGLE_API_KEY": "google-value",
                },
                clear=True,
            ), patch("backend.core.settings.load_dotenv"):
                settings = get_settings()
                self.assertEqual(settings.gemini_api_key, "gemini-value")
                self.assertEqual(settings.google_api_key, "gemini-value")
                self.assertEqual(os.environ["GOOGLE_API_KEY"], "gemini-value")
        finally:
            get_settings.cache_clear()

    def test_google_key_is_used_when_gemini_key_is_missing(self):
        get_settings.cache_clear()
        try:
            with patch.dict(
                os.environ,
                {"GOOGLE_API_KEY": "google-value"},
                clear=True,
            ), patch("backend.core.settings.load_dotenv"):
                settings = get_settings()
                self.assertEqual(settings.gemini_api_key, "google-value")
                self.assertEqual(settings.google_api_key, "google-value")
        finally:
            get_settings.cache_clear()


if __name__ == "__main__":
    unittest.main()
