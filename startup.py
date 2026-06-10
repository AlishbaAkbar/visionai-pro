"""
startup.py
----------
Called once at app boot to ensure model files are present.
Import this at the top of app.py for seamless cloud deployment.

Usage (in app.py, before any engine import):
    import startup  # noqa: F401
"""

import logging
import os
import sys

logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _ensure_models() -> None:
    """Download MobileNet-SSD weights if missing (silent on failure)."""
    try:
        from models.download_models import models_exist, download_models
        if not models_exist():
            logger.info("Model files missing — attempting download …")
            download_models()
    except Exception as exc:
        logger.warning("Model auto-download skipped: %s", exc)


_ensure_models()
