"""Configuration from environment / .env (see .env.example)."""
import os
import secrets

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5000"))
    DATABASE_PATH = os.environ.get(
        "DATABASE_PATH", os.path.join(BASE_DIR, "data", "anpr.db"))
    UPLOAD_DIR = os.environ.get(
        "UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
    # Full path to tesseract.exe on Windows if it is not on PATH, e.g.
    # C:\Program Files\Tesseract-OCR\tesseract.exe
    TESSERACT_CMD = os.environ.get("TESSERACT_CMD") or None
    # Optional: if set, API clients may send header X-API-Key instead of
    # logging in. Leave empty to require login for the API too.
    API_KEY = os.environ.get("API_KEY", "")
    MAX_CONTENT_LENGTH = 64 * 1024 * 1024  # 64 MB uploads (video)
    # Detector engine fallback if settings DB has no value:
    # auto | yolo | classical   (Settings page overrides this)
    DETECTOR_ENGINE = os.environ.get("DETECTOR_ENGINE", "auto")
    YOLO_CONFIDENCE = float(os.environ.get("YOLO_CONFIDENCE", "0.35"))
