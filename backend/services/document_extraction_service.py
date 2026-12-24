"""Extract text from uploaded PDF documents."""

from io import BytesIO
from typing import Any

from PIL import Image
from google import genai
from google.genai import types

from backend.shared.llm.groq_client import GroqClient

# Scanned PDFs: how many pages to read, and the largest image side sent to OCR.
MAX_OCR_PAGES = 5
OCR_IMAGE_SIZE = 2000


class DocumentExtractionService:
    def __init__(
        self,
        groq_api_key: str | None = None,
        groq_model: str = "qwen/qwen3.8-27b",
        timeout_ms: int = 20_000,
        groq_client: GroqClient | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
    ) -> None:
        groq_api_key = groq_api_key or gemini_api_key
        groq_model = groq_model or gemini_model or "qwen/qwen3.8-27b"
        self.groq_api_key = groq_api_key
        self.groq_model = groq_model
        self.timeout_ms = timeout_ms
        self.groq_client = groq_client or GroqClient(
            api_key=groq_api_key,
            model=groq_model,
            timeout_ms=timeout_ms,
        )

    def _groq_extract(self, data: bytes, content_type: str) -> str:
        if not self.groq_api_key:
            raise RuntimeError("OCR engine is unavailable.")
        return self.groq_client.generate_image_content_sync(
            data,
            content_type,
            "Extract all visible test-report text exactly. Preserve labels and values. "
            "Return only the extracted text, with no diagnosis or commentary.",
        )

    def _gemini_extract(self, data: bytes, content_type: str) -> str:
        """Backward-compatible method name; OCR now uses Groq."""
        client = genai.Client(api_key=self.groq_api_key)
        response = client.models.generate_content(
            model=self.groq_model,
            contents=[
                "Extract all visible test-report text exactly.",
                types.Part.from_bytes(data=data, mime_type=content_type),
            ],
        )
        return (response.text or "").strip()

    def _ocr_page_image(self, image: Image.Image) -> str:
        """Read one page image: Tesseract when installed, otherwise Groq vision."""
        import pytesseract

        try:
            return pytesseract.image_to_string(image).strip()
        except pytesseract.TesseractNotFoundError:
            page = image.convert("RGB")
            page.thumbnail((OCR_IMAGE_SIZE, OCR_IMAGE_SIZE))
            buffer = BytesIO()
            page.save(buffer, format="JPEG", quality=90)
            return self._groq_extract(buffer.getvalue(), "image/jpeg")

    def _ocr_scanned_pdf(self, reader: Any) -> str:
        """A scanned PDF has no text layer, only page images: read those images.

        The vision API accepts images, not PDF files, so each page image is sent
        on its own, for at most MAX_OCR_PAGES pages.
        """
        texts = []
        for page in reader.pages[:MAX_OCR_PAGES]:
            for embedded in page.images:
                try:
                    image = embedded.image
                except Exception:  # An image format pypdf cannot decode.
                    continue
                texts.append(self._ocr_page_image(image))
        return "\n\n".join(text for text in texts if text).strip()

    def extract_pdf(
        self,
        data: bytes,
        groq_api_key: str | None = None,
    ) -> dict[str, Any]:
        from pypdf import PdfReader

        if groq_api_key:
            self.groq_api_key = groq_api_key
        reader = PdfReader(BytesIO(data))
        text = "\n\n".join(
            page.extract_text() or ""
            for page in reader.pages
        ).strip()
        method = "pdf_text"
        if not text:
            text = self._ocr_scanned_pdf(reader)
            method = "ocr"
        return {
            "extracted_text": text,
            "source": {
                "page_count": len(reader.pages),
                "extraction_method": method,
            },
        }
