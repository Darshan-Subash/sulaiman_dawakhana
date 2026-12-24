"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

BACKEND_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class Settings:
    app_name: str = "covid-ai-chatbot-api"
    mongodb_uri: str | None = None
    mongodb_database: str = "covid_ai_chatbot"
    mongodb_server_selection_timeout_ms: int = 5_000
    cors_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )
    groq_api_key: str | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_timeout_ms: int = 20_000
    # Backward-compatible aliases for existing integrations and tests.
    gemini_api_key: str | None = None
    google_api_key: str | None = None
    gemini_model: str = "qwen/qwen3.8-27b"
    gemini_timeout_ms: int = 20_000
    max_image_size_bytes: int = 10 * 1024 * 1024
    max_document_size_bytes: int = 15 * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    process_gemini_api_key = os.getenv("GEMINI_API_KEY")
    process_google_api_key = os.getenv("GOOGLE_API_KEY")
    process_gemini_timeout = os.getenv("GEMINI_TIMEOUT_MS")
    process_gemini_model = os.getenv("GEMINI_MODEL")
    load_dotenv(dotenv_path=BACKEND_ENV_FILE, override=False)
    # GROQ_* always wins, even from the file: a GEMINI_* or GOOGLE_* variable left
    # in the terminal must not replace it, because Groq rejects those keys.
    api_key = (
        os.getenv("GROQ_API_KEY")
        or process_gemini_api_key
        or process_google_api_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )
    timeout_text = (
        os.getenv("GROQ_TIMEOUT_MS")
        or process_gemini_timeout
        or os.getenv("GEMINI_TIMEOUT_MS")
        or "20000"
    )
    groq_timeout_ms = int(timeout_text)
    cors_origins = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    )
    if "*" in cors_origins:
        raise ValueError("CORS_ORIGINS must list explicit origins, not '*'.")
    for origin in cors_origins:
        parsed_origin = urlsplit(origin)
        if (
            parsed_origin.scheme not in {"http", "https"}
            or not parsed_origin.netloc
            or parsed_origin.path not in {"", "/"}
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            raise ValueError(f"Invalid CORS origin: {origin}")
    mongodb_timeout_ms = int(
        os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "5000")
    )
    if mongodb_timeout_ms <= 0:
        raise ValueError("MONGODB_SERVER_SELECTION_TIMEOUT_MS must be positive.")
    if groq_timeout_ms <= 0:
        raise ValueError("GROQ_TIMEOUT_MS or GEMINI_TIMEOUT_MS must be positive.")
    groq_model = (
        os.getenv("GROQ_MODEL")
        or process_gemini_model
        or os.getenv("GEMINI_MODEL")
        or "qwen/qwen3.8-27b"
    )
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    return Settings(
        app_name=os.getenv("APP_NAME", "covid-ai-chatbot-api"),
        mongodb_uri=os.getenv("MONGODB_URI"),
        mongodb_database=os.getenv("MONGODB_DATABASE", "covid_ai_chatbot"),
        mongodb_server_selection_timeout_ms=mongodb_timeout_ms,
        cors_origins=cors_origins,
        groq_api_key=api_key,
        groq_model=groq_model,
        groq_timeout_ms=groq_timeout_ms,
        gemini_api_key=api_key,
        google_api_key=api_key,
        gemini_model=groq_model,
        gemini_timeout_ms=groq_timeout_ms,
        max_image_size_bytes=int(
            os.getenv("MAX_IMAGE_SIZE_BYTES", str(10 * 1024 * 1024))
        ),
        max_document_size_bytes=int(
            os.getenv("MAX_DOCUMENT_SIZE_BYTES", str(15 * 1024 * 1024))
        ),
    )
