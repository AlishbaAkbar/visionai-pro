"""
report_generator.py
-------------------
Export pipeline results as structured JSON reports.
Excludes raw image arrays (not JSON-serialisable).
"""

import datetime
import json
from typing import Any, Dict

import numpy as np
import pandas as pd


def _safe(obj: Any) -> Any:
    """Recursively make an object JSON-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return None   # skip raw image arrays
    if isinstance(obj, pd.DataFrame):
        return None   # handled separately
    if isinstance(obj, dict):
        return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(i) for i in obj]
    return obj


def generate_json_report(
    mode: str,
    result: Dict[str, Any],
    image_name: str = "input_image",
) -> bytes:
    """
    Build a JSON report from OCR or Object Detection pipeline output.

    Parameters
    ----------
    mode        : "OCR" or "Object Detection"
    result      : dict returned by engine.pipeline()
    image_name  : original filename for reference

    Returns
    -------
    bytes — UTF-8 encoded JSON
    """
    report: Dict[str, Any] = {
        "visionai_pro_report": {
            "generated_at":  datetime.datetime.now().isoformat(),
            "mode":          mode,
            "image_name":    image_name,
            "project":       "DecodeLabs AI Industrial Training Kit — Project 4",
            "batch":         "2026",
        }
    }

    # ── OCR ───────────────────────────────────────────────────────────────────
    if mode == "OCR":
        report["summary"] = {
            "overall_confidence_pct":  result.get("confidence", 0.0),
            "passes_80pct_threshold":  result.get("passes_threshold", False),
            "word_count":              result.get("word_count", 0),
            "high_confidence_words":   result.get("high_confidence_words", 0),
            "psm_mode":                result.get("psm_used", 3),
            "psm_description":         result.get("psm_description", ""),
            "deskew_angle_deg":        result.get("deskew_angle", 0.0),
        }
        report["extracted_text"] = result.get("text", "")

        word_df: pd.DataFrame = result.get("word_data", pd.DataFrame())
        if not word_df.empty:
            keep = [c for c in ["text", "conf", "left", "top", "width", "height"]
                    if c in word_df.columns]
            report["word_level_data"] = word_df[keep].round(1).to_dict(orient="records")

    # ── Object Detection ──────────────────────────────────────────────────────
    elif mode == "Object Detection":
        report["summary"] = {
            "total_objects_detected": result.get("object_count", 0),
            "unique_classes":         result.get("classes_detected", []),
            "max_confidence_pct":     result.get("max_confidence_pct", 0.0),
            "passes_80pct_threshold": result.get("passes_threshold", False),
            "confidence_threshold":   80.0,
        }
        report["bounding_boxes"] = [
            {
                "class":          d["class_name"],
                "confidence_pct": d["confidence_pct"],
                "box": {
                    "x": d["x"], "y": d["y"],
                    "w": d["w"], "h": d["h"],
                },
            }
            for d in result.get("detections", [])
        ]

    return json.dumps(_safe(report), indent=2, ensure_ascii=False).encode("utf-8")
