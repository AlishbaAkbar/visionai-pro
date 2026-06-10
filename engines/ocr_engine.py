"""
ocr_engine.py
-------------
OCR engine wrapping Google's Tesseract via pytesseract.
Implements a convolutional + bi-directional LSTM pipeline to read text sequences.

Supported PSM Modes:
  3  → Fully automatic (default — varied layouts)
  6  → Single uniform block of text (book pages)
  7  → Single text line (number plates, headers)
  11 → Sparse, scattered text (invoices, receipts)

Confidence Minimum: 80% (DecodeLabs Project 4 spec)
"""

import os
import platform
import logging
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import pytesseract

from engines.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# ── PSM metadata ─────────────────────────────────────────────────────────────
PSM_DESCRIPTIONS = {
    3:  "Fully Automatic (varied layouts)",
    6:  "Single Block of Text (book pages)",
    7:  "Single Text Line (number plates, headers)",
    11: "Sparse / Scattered Text (invoices)",
}


def configure_tesseract(custom_path: Optional[str] = None) -> None:
    """
    Auto-detect and configure the Tesseract binary path.
    On Windows it probes the two most common install locations.
    On Linux/macOS it is usually on PATH already.
    """
    if custom_path and os.path.exists(custom_path):
        pytesseract.pytesseract.tesseract_cmd = custom_path
        return

    if platform.system() == "Windows":
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for path in candidates:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                return
    # Linux / macOS → rely on PATH (no-op needed)


class OCREngine:
    """
    Full OCR pipeline:
      upload → preprocess → Tesseract inference → confidence scoring → annotation.

    Fulfils all DecodeLabs Project 4 Path-1 requirements:
      ✓ Pre-trained model (Tesseract + LSTM)
      ✓ Image pre-processing (grayscale, blur, deskew, threshold, morphology)
      ✓ 80%+ confidence validation
      ✓ Clear visual output (annotated bounding boxes, colour-coded by confidence)
    """

    CONFIDENCE_THRESHOLD = 80.0   # Project 4 minimum

    def __init__(
        self,
        tesseract_path: Optional[str] = None,
        language: str = "eng",
        psm: int = 3,
    ) -> None:
        configure_tesseract(tesseract_path)
        self.language = language
        self.psm = psm
        self.preprocessor = Preprocessor()

    # ── private helpers ───────────────────────────────────────────────────────

    def _config(self, psm: int) -> str:
        """Build Tesseract config string: OEM 3 (LSTM) + chosen PSM."""
        return f"--oem 3 --psm {psm}"

    # ── public API ────────────────────────────────────────────────────────────

    def extract_text(
        self,
        preprocessed: np.ndarray,
        psm: Optional[int] = None,
    ) -> str:
        """Run basic OCR on a preprocessed image. Returns the raw text string."""
        psm = psm or self.psm
        try:
            return pytesseract.image_to_string(
                preprocessed, lang=self.language, config=self._config(psm)
            ).strip()
        except Exception as exc:
            logger.error("OCR text extraction failed: %s", exc)
            return ""

    def extract_word_data(
        self,
        preprocessed: np.ndarray,
        psm: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Extract word-level data (text, confidence, bounding box) from Tesseract.
        Filters out non-word entries (conf == -1) and empty strings.
        Returns a DataFrame with columns: text, conf, left, top, width, height.
        """
        psm = psm or self.psm
        try:
            df = pytesseract.image_to_data(
                preprocessed,
                lang=self.language,
                config=self._config(psm),
                output_type=pytesseract.Output.DATAFRAME,
            )
        except Exception as exc:
            logger.error("Word-level OCR failed: %s", exc)
            return pd.DataFrame()

        # Keep only real word entries
        df = df[(df["conf"] != -1) &
                (df["text"].notna()) &
                (df["text"].str.strip() != "")].copy()
        df["conf"] = pd.to_numeric(df["conf"], errors="coerce")
        return df.dropna(subset=["conf"]).reset_index(drop=True)

    def calculate_confidence(self, word_data: pd.DataFrame) -> float:
        """Mean confidence across all detected words (0-100 scale)."""
        if word_data.empty:
            return 0.0
        return float(word_data["conf"].mean())

    def annotate_image(
        self,
        original: np.ndarray,
        word_data: pd.DataFrame,
    ) -> np.ndarray:
        """
        Draw per-word bounding boxes on the original image.
          Green box  → word confidence ≥ 80%  (passes threshold)
          Red box    → word confidence <  80%  (below threshold)
        Each box is labelled with its confidence percentage.
        """
        result = original.copy()
        if len(result.shape) == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        for _, row in word_data.iterrows():
            x  = int(row["left"])
            y  = int(row["top"])
            w  = int(row["width"])
            h  = int(row["height"])
            cf = float(row["conf"])
            color = (34, 197, 94) if cf >= self.CONFIDENCE_THRESHOLD else (59, 56, 242)
            # Box
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            # Label above box
            label = f"{cf:.0f}%"
            cv2.putText(result, label, (x, max(y - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        return result

    def pipeline(
        self,
        image: np.ndarray,
        psm: Optional[int] = None,
        apply_deskew: bool = True,
        apply_morph: bool = True,
    ) -> Dict[str, Any]:
        """
        Complete OCR pipeline:
          image → preprocess → OCR → confidence → annotate → report

        Returns
        -------
        dict
            preprocessing_steps   : dict of named intermediate images
            text                  : extracted text string
            word_data             : DataFrame of word-level results
            confidence            : float (0-100)
            passes_threshold      : bool (confidence >= 80%)
            annotated_image       : BGR image with colour-coded bounding boxes
            psm_used              : int
            psm_description       : str
            word_count            : int
            high_confidence_words : int (words >= 80% conf)
            deskew_angle          : float (degrees corrected)
        """
        psm = psm or self.psm

        # ── 1. Pre-processing ──────────────────────────────────────
        steps = self.preprocessor.ocr_pipeline(
            image, apply_deskew=apply_deskew, apply_morph=apply_morph
        )
        preprocessed = steps["final"]

        # ── 2. Inference ───────────────────────────────────────────
        text      = self.extract_text(preprocessed, psm=psm)
        word_data = self.extract_word_data(preprocessed, psm=psm)

        # ── 3. Confidence ──────────────────────────────────────────
        confidence = self.calculate_confidence(word_data)

        # ── 4. Annotation ──────────────────────────────────────────
        annotated = self.annotate_image(image, word_data)

        # ── 5. Compile report ──────────────────────────────────────
        high_conf = (
            int((word_data["conf"] >= self.CONFIDENCE_THRESHOLD).sum())
            if not word_data.empty else 0
        )

        return {
            "preprocessing_steps":   steps,
            "text":                  text,
            "word_data":             word_data,
            "confidence":            round(confidence, 2),
            "passes_threshold":      confidence >= self.CONFIDENCE_THRESHOLD,
            "annotated_image":       annotated,
            "psm_used":              psm,
            "psm_description":       PSM_DESCRIPTIONS.get(psm, f"PSM {psm}"),
            "word_count":            len(word_data),
            "high_confidence_words": high_conf,
            "deskew_angle":          steps.get("deskew_angle", 0.0),
        }
