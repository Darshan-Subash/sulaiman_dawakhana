"""Coordinates independent image/text inference and prediction persistence."""

import asyncio
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from PIL import Image

from backend.core.database.repositories import (
    ConversationRepository,
    MessageRepository,
    PredictionRepository,
    UploadedCovidXrayRepository,
)
from backend.models.covid_symptom_model import (
    CovidSymptomModel,
    shared_covid_symptom_model,
)
from backend.modules.prediction.ml.model_router import AIModelRouter
from backend.shared.preprocessing.image_preprocessing import preprocess_image
from backend.shared.preprocessing.text_preprocessing import (
    missing_fields,
    preprocess_text,
)
from backend.modules.assessment.public import announcement, ask_next, assess


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionService:
    def __init__(
        self,
        database: Any | None = None,
        router: AIModelRouter | None = None,
        covid_symptom_model: CovidSymptomModel | None = None,
    ) -> None:
        self.database = database
        self.router = router or AIModelRouter()
        self.covid_symptom_model = covid_symptom_model or shared_covid_symptom_model()
        self.conversations = ConversationRepository(database) if database is not None else None
        self.predictions = PredictionRepository(database) if database is not None else None
        self.messages = MessageRepository(database) if database is not None else None
        self.uploaded_xrays = (
            UploadedCovidXrayRepository(database) if database is not None else None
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
            else:
                await self.conversations.touch(conversation_id, utc_now())
        return conversation_id

    async def _persist_prediction(
        self,
        conversation_id: str,
        model_type: str,
        prediction: str,
        confidence: float | None,
        announce: bool,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prediction_id = f"pred_{uuid4().hex}"
        created_at = utc_now()
        outcome: dict[str, Any] = {
            "prediction": prediction,
            "confidence": confidence,
            **(extra or {}),
        }
        assessment = assess({**outcome, "model_type": model_type})
        guidance = assessment["message"]
        if announce and assessment["level"] == "questions":
            outcome["follow_up"] = ask_next(None)
        result = {
            "prediction_id": prediction_id,
            "conversation_id": conversation_id,
            "model_type": model_type,
            "model_name": f"covid_{model_type}_model",
            "prediction": prediction,
            "confidence": confidence,
            "guidance": guidance,
            "assessment": assessment,
            "created_at": created_at,
            **(extra or {}),
        }
        if self.predictions is not None:
            await self.predictions.insert(
                {
                    "prediction_id": prediction_id,
                    "conversation_id": conversation_id,
                    "input_type": model_type,
                    "model_name": f"covid_{model_type}_model",
                    "guidance": guidance,
                    "created_at": created_at,
                    **outcome,
                }
            )
        if announce and self.messages is not None:
            await self.messages.insert(
                {
                    "message_id": f"msg_{uuid4().hex}",
                    "conversation_id": conversation_id,
                    "role": "assistant",
                    "content": announcement(outcome),
                    "message_type": "prediction",
                    "prediction_id": prediction_id,
                    "created_at": created_at,
                }
            )
        return result

    async def predict_text(
        self,
        text: str | None,
        conversation_id: str | None = None,
        features: dict[str, Any] | None = None,
        announce: bool = False,
    ) -> dict[str, Any]:
        conversation_id = await self._ensure_conversation(conversation_id)
        processed = preprocess_text(text=text, **(features or {}))
        prediction, confidence = await asyncio.to_thread(self.router.predict_text, processed)
        extra: dict[str, Any] = {}
        missing = missing_fields(processed)
        if missing:
            important = await asyncio.to_thread(self.router.important_text_features)
            extra = {
                "missing_fields": missing,
                "important_missing_fields": [name for name in missing if name in important],
            }
        result = await self._persist_prediction(
            conversation_id,
            "text",
            prediction,
            confidence,
            announce,
            extra,
        )
        return result

    async def predict_covid_symptoms(
        self,
        features: dict[str, int],
        conversation_id: str,
    ) -> dict[str, Any]:
        conversation_id = await self._ensure_conversation(conversation_id)
        prediction = await asyncio.to_thread(self.covid_symptom_model.predict, features)
        return await self._persist_prediction(
            conversation_id,
            "symptom",
            prediction,
            None,
            announce=False,
        )

    async def predict_image(
        self,
        image_bytes: bytes,
        content_type: str,
        conversation_id: str | None = None,
        filename: str | None = None,
        announce: bool = False,
    ) -> dict[str, Any]:
        conversation_id = await self._ensure_conversation(conversation_id)
        image = await asyncio.to_thread(preprocess_image, image_bytes)
        if self.uploaded_xrays is not None:
            await self.uploaded_xrays.insert(
                {
                    "file_id": f"file_{uuid4().hex}",
                    "conversation_id": conversation_id,
                    "filename": filename or "upload",
                    "content_type": content_type,
                    "file_size": len(image_bytes),
                    "storage_type": "temporary",
                    "storage_reference": None,
                    "created_at": utc_now(),
                }
            )
        prediction, confidence = await asyncio.to_thread(self.router.predict_image, image)
        return await self._persist_prediction(
            conversation_id,
            "image",
            prediction,
            confidence,
            announce,
        )
