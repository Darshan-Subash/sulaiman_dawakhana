import asyncio
import logging
from pathlib import PurePath
from uuid import uuid4

from fastapi import APIRouter, File, Form, Request, UploadFile
from pymongo.errors import PyMongoError

from backend.core.http.errors import api_error
from backend.core import get_settings
from backend.shared.llm.groq_client import GroqClientError
from backend.guardrails.input_validation import (
    DOCUMENT_UPLOAD,
    image_as_report_error,
    too_large_error,
    unsupported_type_error,
)
from backend.services.chat_service import ChatService
from backend.services.document_extraction_service import DocumentExtractionService


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/extract")
async def extract_document(
    file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    http_request: Request = None,
):
    if error := image_as_report_error(file.content_type):
        return api_error(*error)
    if error := unsupported_type_error(DOCUMENT_UPLOAD, file.content_type):
        return api_error(*error)

    max_bytes = get_settings().max_document_size_bytes
    data = await file.read(max_bytes + 1)
    if error := too_large_error(DOCUMENT_UPLOAD, len(data), max_bytes):
        return api_error(*error)

    if error := image_as_report_error(file.content_type, data):
        return api_error(*error)

    filename = PurePath(file.filename or "document").name
    try:
        settings = get_settings()
        service = DocumentExtractionService(
            groq_api_key=settings.groq_api_key,
            groq_model=settings.groq_model,
            timeout_ms=settings.groq_timeout_ms,
        )
        extracted = await asyncio.to_thread(service.extract_pdf, data)
    except GroqClientError as exc:
        return api_error(exc.status_code, exc.api_code, exc.public_message)
    except RuntimeError as exc:
        return api_error(
            503,
            "AI_SERVICE_UNAVAILABLE",
            str(exc),
        )
    except ValueError as exc:
        return api_error(
            422,
            "DOCUMENT_UNREADABLE",
            str(exc),
        )

    document_id = f"doc_{uuid4().hex}"
    database = getattr(http_request.app.state, "mongodb_database", None)
    if database is not None:
        try:
            conversation_id = await ChatService(database=database).add_report(
                {
                    "file_id": document_id,
                    "conversation_id": conversation_id,
                    "filename": filename,
                    "content_type": file.content_type,
                    "file_size": len(data),
                    "storage_type": "temporary",
                    "storage_reference": None,
                    "extracted_text": extracted["extracted_text"],
                }
            )
        except PyMongoError:
            logger.exception("Could not save the uploaded test report")

    return {
        "data": {
            "document_id": document_id,
            "conversation_id": conversation_id,
            "extracted_text": extracted["extracted_text"],
            "source": {
                "filename": filename,
                "content_type": file.content_type,
                "file_size": len(data),
                **extracted["source"],
            },
        }
    }
