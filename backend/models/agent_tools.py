"""Narrow ADK tools for collecting and using text-prediction inputs."""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from google.adk.tools import FunctionTool
from pydantic import ValidationError

from backend.core.database.repositories import (
    ConversationRepository,
    PredictionRepository,
)
from backend.shared.llm.gemini_client import (
    GeminiClientError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from backend.guardrails.agent_limits import (
    MAX_PREDICTIONS_PER_REQUEST,
    MAX_TOOL_CALLS,
)
from backend.guardrails.result_protection import explainable_result
from backend.shared.preprocessing.text_preprocessing import (
    MIN_VALUES_FOR_PREDICTION,
    TEXT_FEATURE_NAMES,
    enough_values_to_predict,
    calculate_absolute_counts,
    preprocess_text,
)
from backend.modules.prediction.schemas import TextPredictionRequest
from backend.modules.prediction.public import PredictionService

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS_PER_REQUEST = MAX_TOOL_CALLS
SEX_VALUES = {"male", "m", "1", "true", "female", "f", "0", "false"}


class AgentToolExecutionError(GeminiClientError):
    status_code = 500
    api_code = "INTERNAL_ERROR"
    public_message = "The AI assistant could not complete the request."


@dataclass
class AgentToolContext:
    conversation_id: str
    conversations: ConversationRepository
    predictions: PredictionRepository
    prediction_service: PredictionService
    initial_confirmation_status: str | None
    confirmation_summary_shown_at_start: bool
    current_values: dict[str, Any]
    user_confirmed_in_message: bool = False
    tool_call_limit: int = MAX_TOOL_CALLS_PER_REQUEST
    tool_call_count: int = 0
    changed_value_fields: set[str] = field(default_factory=set)
    prediction_call_count: int = 0
    recorded_prediction: dict[str, Any] | None = None
    execution_error: GeminiClientError | None = None


def _tool_error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


def _begin_tool_call(context: AgentToolContext) -> dict[str, Any] | None:
    context.tool_call_count += 1
    if context.tool_call_count <= context.tool_call_limit:
        return None

    error = AgentToolExecutionError()
    context.execution_error = error
    return _tool_error(error.api_code, error.public_message)


def _record_exception(
    context: AgentToolContext, exception: Exception
) -> dict[str, Any]:
    if isinstance(exception, GeminiClientError):
        error = exception
    elif isinstance(exception, (TimeoutError,)):
        error = GeminiTimeoutError()
    elif isinstance(exception, FileNotFoundError):
        error = GeminiUnavailableError()
    else:
        logger.exception("Agent tool failed")
        error = AgentToolExecutionError()

    context.execution_error = error
    return _tool_error(error.api_code, error.public_message)


def _validate_value(name: str, value: Any) -> Any:
    if name not in TEXT_FEATURE_NAMES:
        raise ValueError("This field is not a text-model input.")
    if value is None:
        raise ValueError("Null values are not accepted; leave this field missing.")

    request = TextPredictionRequest.model_validate({"text": "validate", name: value})
    normalized = getattr(request, name)
    if name == "sex":
        if isinstance(normalized, str) and normalized.strip().lower() not in SEX_VALUES:
            raise ValueError("sex must be male/female or one of m/f/1/0/true/false.")
        if not isinstance(normalized, str) and (
            isinstance(normalized, bool) or float(normalized) not in {0.0, 1.0}
        ):
            raise ValueError("Numeric sex values must be 0 or 1.")
        defaults = {field_name: 0.0 for field_name in TEXT_FEATURE_NAMES}
        defaults[name] = normalized
        normalized = preprocess_text(**defaults)[name]
    return normalized


def _missing_fields(values: dict[str, Any]) -> list[str]:
    return [
        name
        for name in TEXT_FEATURE_NAMES
        if name not in values or values[name] is None
    ]


def _calculated_counts(
    stored: dict[str, Any], accepted: dict[str, Any]
) -> dict[str, float]:
    """Absolute counts to fill in, never replacing one the user or lab gave."""
    previous = calculate_absolute_counts(stored)
    return {
        name: count
        for name, count in calculate_absolute_counts({**stored, **accepted}).items()
        if name not in accepted
        # A stored count equal to the old calculation was calculated, so keep it in step.
        and (stored.get(name) is None or stored[name] == previous.get(name))
        and stored.get(name) != count
    }


def _public_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        "prediction_id": prediction["prediction_id"],
        "prediction": prediction["prediction"],
        "confidence": prediction.get("confidence"),
        "guidance": prediction.get("guidance"),
        "missing_fields": prediction.get("missing_fields") or [],
        "important_missing_fields": prediction.get("important_missing_fields") or [],
    }


def _explained_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    """What a tool hands Gemini: never a raw COVID label below the COVID band."""
    return {"prediction_id": prediction["prediction_id"], **explainable_result(prediction)}


_NO_ARGUMENTS: dict[str, Any] = {"type": "object", "properties": {}}

# JSON schemas for the tools' arguments, in the form Groq's tool calling needs.
TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    "save_collected_values": {
        "type": "object",
        "properties": {
            "values": {
                "type": "object",
                "description": (
                    "Blood-count fields the user supplied, by field name. Include "
                    "only fields the user gave; never guess a missing value. Copy "
                    "each number as printed, without converting units."
                ),
                "properties": {
                    name: (
                        {"type": "string", "description": "male or female"}
                        if name == "sex"
                        else {"type": "number"}
                    )
                    for name in TEXT_FEATURE_NAMES
                },
            }
        },
        "required": ["values"],
    },
    "confirm_values": _NO_ARGUMENTS,
    "predict_text": _NO_ARGUMENTS,
    "get_prediction": {
        "type": "object",
        "properties": {"prediction_id": {"type": "string"}},
        "required": ["prediction_id"],
    },
}


@dataclass(frozen=True)
class GroqTool:
    """A tool as offered to Groq's tool calling; `function` does the work."""

    name: str
    description: str
    function: Callable[..., Any]
    parameters: dict[str, Any]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def groq_tool(function: Callable[..., Any]) -> GroqTool:
    return GroqTool(
        name=function.__name__,
        description=(function.__doc__ or "").strip(),
        function=function,
        parameters=TOOL_PARAMETERS[function.__name__],
    )


def create_agent_tools(
    context: AgentToolContext,
    function_tool_factory: Callable[[Callable[..., Any]], Any] = FunctionTool,
) -> list[Any]:
    async def save_collected_values(values: dict[str, Any]) -> dict[str, Any]:
        """Validate and save supplied blood-count fields; nulls are not stored."""
        limit_error = _begin_tool_call(context)
        if limit_error is not None:
            return limit_error
        if not isinstance(values, dict):
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "values must be an object containing blood-count fields.",
            )

        accepted: dict[str, Any] = {}
        rejected: dict[str, str] = {}
        for name, value in values.items():
            try:
                accepted[name] = _validate_value(name, value)
            except (ValidationError, TypeError, ValueError) as exc:
                rejected[name] = str(exc)

        calculated: dict[str, float] = {}
        if accepted:
            calculated = _calculated_counts(context.current_values, accepted)
            try:
                context.current_values = (
                    await context.conversations.merge_collected_values(
                        context.conversation_id, {**accepted, **calculated}
                    )
                )
            except Exception as exc:
                return _record_exception(context, exc)
            context.changed_value_fields.update(accepted, calculated)

        return {
            "ok": True,
            "accepted_fields": accepted,
            "calculated_fields": calculated,
            "rejected_fields": rejected,
            "still_missing_fields": _missing_fields(context.current_values),
        }

    async def confirm_values() -> dict[str, Any]:
        """Confirm values only after a prior-turn summary and with no edits this turn."""
        limit_error = _begin_tool_call(context)
        if limit_error is not None:
            return limit_error
        if context.recorded_prediction is not None:
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "The values were already confirmed and the prediction has run; "
                "explain recorded_prediction.",
            )
        if (
            context.initial_confirmation_status != "awaiting_confirmation"
            or not context.confirmation_summary_shown_at_start
            or not context.user_confirmed_in_message
            or context.changed_value_fields
        ):
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "Values can only be confirmed when the user replies CONFIRM after their summary was shown, with no edits in this turn.",
            )

        try:
            confirmed = await context.conversations.confirm_collected_values(
                context.conversation_id
            )
        except Exception as exc:
            return _record_exception(context, exc)
        if not confirmed:
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "The values are no longer awaiting confirmation.",
            )

        context.current_values["confirmation_status"] = "confirmed"
        return {"ok": True, "confirmation_status": "confirmed"}

    async def predict_text() -> dict[str, Any]:
        """Run the text model once, only for confirmed values; some may be missing."""
        limit_error = _begin_tool_call(context)
        if limit_error is not None:
            return limit_error
        if context.current_values.get("confirmation_status") != "confirmed":
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "Confirm all collected values before requesting a prediction.",
            )
        if context.prediction_call_count >= MAX_PREDICTIONS_PER_REQUEST:
            return _tool_error(
                "SCHEMA_VALIDATION_ERROR",
                "Only one prediction may be run in a chat request.",
            )

        try:
            stored_values = await context.conversations.get_collected_values(
                context.conversation_id
            )
            if stored_values.get("confirmation_status") != "confirmed":
                context.current_values = stored_values
                return _tool_error(
                    "SCHEMA_VALIDATION_ERROR",
                    "Confirm all collected values before requesting a prediction.",
                )
            if not enough_values_to_predict(stored_values):
                return _tool_error(
                    "SCHEMA_VALIDATION_ERROR",
                    f"Prediction needs at least {MIN_VALUES_FOR_PREDICTION} of the "
                    f"22 values. Still missing: {', '.join(_missing_fields(stored_values))}.",
                )

            context.prediction_call_count += 1
            # Missing values go to the model as None; its imputer fills them in.
            features = {name: stored_values.get(name) for name in TEXT_FEATURE_NAMES}
            result = await context.prediction_service.predict_text(
                text=None,
                conversation_id=context.conversation_id,
                features=features,
            )
            prediction_id = result.get("prediction_id")
            stored_prediction = (
                await context.predictions.find_by_application_id(
                    "prediction_id", prediction_id
                )
                if isinstance(prediction_id, str)
                else None
            )
            if (
                stored_prediction is None
                or stored_prediction.get("conversation_id") != context.conversation_id
            ):
                raise AgentToolExecutionError()
            context.recorded_prediction = _public_prediction(stored_prediction)
            if not await context.conversations.reset_confirmation(
                context.conversation_id
            ):
                raise AgentToolExecutionError()
            context.current_values["confirmation_status"] = (
                "awaiting_confirmation"
            )
        except (ValueError, ValidationError) as exc:
            return _tool_error("SCHEMA_VALIDATION_ERROR", str(exc))
        except Exception as exc:
            return _record_exception(context, exc)

        return {
            "ok": True,
            "recorded_prediction": _explained_prediction(context.recorded_prediction),
        }

    async def get_prediction(prediction_id: str) -> dict[str, Any]:
        """Read a prediction only when it belongs to this conversation."""
        limit_error = _begin_tool_call(context)
        if limit_error is not None:
            return limit_error
        try:
            prediction = await context.predictions.find_by_application_id(
                "prediction_id", prediction_id
            )
            if (
                prediction is None
                or prediction.get("conversation_id") != context.conversation_id
            ):
                return _tool_error("NOT_FOUND", "Prediction not found.")
            return {"ok": True, "recorded_prediction": _explained_prediction(prediction)}
        except Exception as exc:
            return _record_exception(context, exc)

    return [
        function_tool_factory(save_collected_values),
        function_tool_factory(confirm_values),
        function_tool_factory(predict_text),
        function_tool_factory(get_prediction),
    ]
