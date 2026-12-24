import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.core import settings as settings_module


class SettingsEnvFileTests(unittest.TestCase):
    def setUp(self) -> None:
        settings_module.get_settings.cache_clear()

    def tearDown(self) -> None:
        settings_module.get_settings.cache_clear()

    def test_env_file_location_is_the_backend_directory(self) -> None:
        self.assertEqual(
            settings_module.BACKEND_ENV_FILE,
            Path(__file__).resolve().parents[1] / ".env",
        )

    def test_loads_backend_env_file_by_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "MONGODB_URI=mongodb://from-file\nGEMINI_API_KEY=file-key\n",
                encoding="utf-8",
            )
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(settings_module, "BACKEND_ENV_FILE", env_file),
            ):
                settings = settings_module.get_settings()

                self.assertEqual(settings.mongodb_uri, "mongodb://from-file")
                self.assertEqual(settings.gemini_api_key, "file-key")
                self.assertEqual(settings.google_api_key, "file-key")
                self.assertEqual(os.environ["GOOGLE_API_KEY"], "file-key")

    def test_process_environment_takes_precedence_over_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "MONGODB_URI=mongodb://from-file\nGEMINI_API_KEY=file-key\n",
                encoding="utf-8",
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "MONGODB_URI": "mongodb://from-process",
                        "GEMINI_API_KEY": "process-key",
                        "GOOGLE_API_KEY": "older-google-key",
                    },
                    clear=True,
                ),
                patch.object(settings_module, "BACKEND_ENV_FILE", env_file),
            ):
                settings = settings_module.get_settings()

                self.assertEqual(settings.mongodb_uri, "mongodb://from-process")
                self.assertEqual(settings.gemini_api_key, "process-key")
                self.assertEqual(settings.google_api_key, "process-key")

    def test_groq_settings_in_env_file_beat_leftover_gemini_variables(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "GROQ_API_KEY=groq-key\nGROQ_MODEL=groq-model\nGROQ_TIMEOUT_MS=9000\n",
                encoding="utf-8",
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "GEMINI_API_KEY": "leftover-key",
                        "GOOGLE_API_KEY": "leftover-google-key",
                        "GEMINI_MODEL": "leftover-model",
                        "GEMINI_TIMEOUT_MS": "1",
                    },
                    clear=True,
                ),
                patch.object(settings_module, "BACKEND_ENV_FILE", env_file),
            ):
                settings = settings_module.get_settings()

                self.assertEqual(settings.groq_api_key, "groq-key")
                self.assertEqual(settings.groq_model, "groq-model")
                self.assertEqual(settings.groq_timeout_ms, 9000)

    def test_reads_cors_origins_and_database_timeout_from_environment(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CORS_ORIGINS": " https://clinic.vercel.app,https://preview.vercel.app ",
                "MONGODB_SERVER_SELECTION_TIMEOUT_MS": "9000",
            },
            clear=True,
        ):
            settings = settings_module.get_settings()

        self.assertEqual(
            settings.cors_origins,
            ("https://clinic.vercel.app", "https://preview.vercel.app"),
        )
        self.assertEqual(settings.mongodb_server_selection_timeout_ms, 9000)

    def test_rejects_wildcard_cors_origins(self) -> None:
        with patch.dict(os.environ, {"CORS_ORIGINS": "*"}, clear=True):
            with self.assertRaisesRegex(ValueError, "explicit origins"):
                settings_module.get_settings()

    def test_rejects_invalid_origins_and_nonpositive_timeouts(self) -> None:
        with patch.dict(
            os.environ,
            {"CORS_ORIGINS": "https://clinic.vercel.app/path"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "Invalid CORS origin"):
                settings_module.get_settings()

        with patch.dict(
            os.environ, {"GEMINI_TIMEOUT_MS": "0"}, clear=True
        ), patch.object(settings_module, "load_dotenv"):
            with self.assertRaisesRegex(ValueError, "GEMINI_TIMEOUT_MS"):
                settings_module.get_settings()


if __name__ == "__main__":
    unittest.main()
