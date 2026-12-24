"""Uploaded test reports are saved with their conversation and used in replies."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from pymongo.errors import PyMongoError

from backend import main
from backend.services.chat_service import ChatService
from backend.services.document_extraction_service import DocumentExtractionService

EXTRACTED = {
    "extracted_text": "Hemoglobin 12.5 g/dL",
    "source": {"page_count": 1, "extraction_method": "ocr"},
}


def make_database() -> MagicMock:
    collections: dict[str, MagicMock] = {}

    def get_collection(name: str) -> MagicMock:
        if name not in collections:
            collection = MagicMock()
            collection.insert_one = AsyncMock()
            collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))
            collection.delete_many = AsyncMock(return_value=MagicMock(deleted_count=1))
            collections[name] = collection
        return collections[name]

    database = MagicMock()
    database.__getitem__.side_effect = get_collection
    return database


class UploadedReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.database = make_database()
        patcher = patch.object(
            main.app.state, "mongodb_database", self.database, create=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def request(self, method: str, path: str, **kwargs) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            return await client.request(method, path, **kwargs)

    async def upload(self, data=None) -> httpx.Response:
        with patch(
            "backend.documents.DocumentExtractionService.extract_pdf",
            return_value=EXTRACTED,
        ):
            return await self.request(
                "POST",
                "/api/v1/documents/extract",
                files={"file": ("report.pdf", b"%PDF-", "application/pdf")},
                data=data if data is not None else {"conversation_id": "conv_1"},
            )

    async def test_upload_saves_the_report_text_with_the_conversation(self) -> None:
        response = await self.upload()

        self.assertEqual(response.status_code, 200)
        insert = self.database["uploaded_test_reports"].insert_one
        insert.assert_awaited_once()
        record = dict(insert.await_args.args[0])
        record.pop("_id", None)
        self.assertIsNotNone(record.pop("created_at").tzinfo)
        self.assertEqual(
            record,
            {
                "file_id": response.json()["data"]["document_id"],
                "conversation_id": "conv_1",
                "filename": "report.pdf",
                "content_type": "application/pdf",
                "file_size": 5,
                "storage_type": "temporary",
                "storage_reference": None,
                "extracted_text": "Hemoglobin 12.5 g/dL",
            },
        )
        self.database["uploaded_covid_xrays"].insert_one.assert_not_awaited()

    async def test_database_failure_still_returns_the_extracted_text(self) -> None:
        self.database["uploaded_test_reports"].insert_one.side_effect = PyMongoError()

        with self.assertLogs("backend.documents", level="ERROR"):
            response = await self.upload()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["data"]["extracted_text"], "Hemoglobin 12.5 g/dL"
        )

    async def test_deleting_a_conversation_deletes_both_kinds_of_upload(self) -> None:
        response = await self.request("DELETE", "/api/v1/chat/conv_1")

        self.assertEqual(response.status_code, 200)
        for name in ("uploaded_covid_xrays", "uploaded_test_reports"):
            self.database[name].delete_many.assert_awaited_once_with(
                {"conversation_id": "conv_1"}
            )

    async def test_upload_adds_the_report_text_to_the_chat(self) -> None:
        await self.upload()

        message = self.database["messages"].insert_one.await_args.args[0]
        self.assertEqual(message["conversation_id"], "conv_1")
        self.assertEqual(message["role"], "assistant")
        self.assertIn("report.pdf", message["content"])
        self.assertIn("Hemoglobin 12.5 g/dL", message["content"])

    async def test_upload_before_any_message_starts_a_conversation(self) -> None:
        self.database["conversations"].find_one = AsyncMock(return_value=None)

        conversation_id = (await self.upload(data={})).json()["data"]["conversation_id"]

        self.assertTrue(conversation_id)
        started = self.database["conversations"].insert_one.await_args.args[0]
        report = self.database["uploaded_test_reports"].insert_one.await_args.args[0]
        self.assertEqual(started["conversation_id"], conversation_id)
        self.assertEqual(report["conversation_id"], conversation_id)


class ReportInReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_assistant_receives_the_reports_of_this_conversation(self) -> None:
        gemini = MagicMock(generate_content=AsyncMock(return_value="Your report says..."))
        service = ChatService(database=make_database(), gemini_client=gemini)
        service.messages.list_for_conversation = AsyncMock(return_value=[])
        service.reports.list_for_conversation = AsyncMock(
            return_value=[
                {"filename": "cbc.pdf", "extracted_text": "Hemoglobin 12.5 g/dL"},
                {"filename": "older.pdf"},
            ]
        )

        await service.send_message("What does my report say?", "conv_1")

        service.reports.list_for_conversation.assert_awaited_once_with("conv_1")
        prompt, instruction = gemini.generate_content.await_args.args
        self.assertEqual(
            json.loads(prompt)["uploaded_test_reports"],
            [{"filename": "cbc.pdf", "text": "Hemoglobin 12.5 g/dL"}],
        )
        self.assertIn("uploaded_test_reports", instruction)


class ScannedReportTests(unittest.TestCase):
    def test_scans_are_read_with_the_configured_gemini_model(self) -> None:
        with patch("backend.services.document_extraction_service.genai.Client") as client:
            generate = client.return_value.models.generate_content
            generate.return_value = SimpleNamespace(text="Hemoglobin 12.5")
            service = DocumentExtractionService("key", "configured-model")

            service._gemini_extract(b"scan", "application/pdf")

        self.assertEqual(generate.call_args.kwargs["model"], "configured-model")


if __name__ == "__main__":
    unittest.main()
