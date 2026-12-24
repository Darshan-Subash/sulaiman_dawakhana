import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from backend.main import app


class StartupImportTests(unittest.TestCase):
    def test_startup_defers_model_and_ocr_dependencies(self) -> None:
        script = (
            "import backend.main, sys; "
            "heavy = {'google.adk', 'torch', 'torchvision', 'xgboost', "
            "'pandas', 'pytesseract'} & sys.modules.keys(); "
            "assert not heavy, sorted(heavy)"
        )
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )


class APISkeletonTests(unittest.IsolatedAsyncioTestCase):
    async def test_document_extraction_rejects_unsupported_types(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/api/v1/documents/extract",
                files={"file": ("report.txt", b"Lab Report\nHemoglobin 12.5", "text/plain")},
            )

        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["error"]["code"], "UNSUPPORTED_MEDIA_TYPE")

    async def test_pdf_document_extraction_returns_page_count(self) -> None:
        content = b"BT /F1 12 Tf 72 720 Td (Hemoglobin 12.5) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n"
            + content + b"\nendstream",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for index, obj in enumerate(objects, start=1):
            offsets.append(len(pdf))
            pdf.extend(f"{index} 0 obj\n".encode("ascii"))
            pdf.extend(obj)
            pdf.extend(b"\nendobj\n")
        xref = len(pdf)
        pdf.extend(b"xref\n0 6\n")
        pdf.extend(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
        pdf.extend(
            b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"
            + str(xref).encode("ascii")
            + b"\n%%EOF\n"
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/api/v1/documents/extract",
                files={"file": ("report.pdf", bytes(pdf), "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()["data"]
        self.assertEqual(body["source"]["page_count"], 1)
        self.assertIn("Hemoglobin 12.5", body["extracted_text"])

    async def test_an_image_is_rejected_as_a_test_report(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for name, data, content_type in (
                ("report.png", png, "image/png"),
                ("photo.heic", b"heic", "image/heic"),
                ("renamed.pdf", png, "application/pdf"),
                ("renamed.pdf", b"\xff\xd8\xff\xe0", "application/pdf"),
            ):
                with self.subTest(name=name, content_type=content_type):
                    response = await client.post(
                        "/api/v1/documents/extract",
                        files={"file": (name, data, content_type)},
                    )
                    self.assertEqual(response.status_code, 415)
                    self.assertIn(
                        "Images are not accepted", response.json()["error"]["message"]
                    )

    async def test_health_endpoint_uses_contract_envelope(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get("/api/v1/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "data": {
                    "status": "ok",
                    "service": "covid-ai-chatbot-api",
                }
            },
        )

    async def test_text_request_validation_uses_error_envelope(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post("/api/v1/predict/text", json={"text": ""})

        self.assertEqual(response.status_code, 422)
        body = response.json()
        self.assertEqual(body["error"]["code"], "SCHEMA_VALIDATION_ERROR")

    async def test_unknown_route_uses_shared_error_envelope(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get("/api/v1/does-not-exist")

        self.assertEqual(response.status_code, 404)
        body = response.json()["error"]
        self.assertEqual(body["code"], "NOT_FOUND")
        self.assertTrue(body["request_id"].startswith("req_"))


if __name__ == "__main__":
    unittest.main()
