"""
object_detection.py
-------------------
Object Detection engine using MobileNet-SSD via OpenCV's DNN module.

Architecture — MobileNet v3 + SSD (Single Shot Detector):
  ├─ Backbone  : Depthwise separable convolutions (fast, edge-device optimised)
  ├─ Head      : Single forward pass → class labels + box coordinates (no RPN needed)
  └─ Output    : (X, Y, W, H) bounding boxes in pixel space + confidence scores

Pre-processing (blobFromImage):
  scalefactor = 1 / 127.5   → normalise pixel range
  size        = (300, 300)  → model input dimensions
  mean        = 127.5       → per-channel mean subtraction

Confidence Threshold: 80% minimum (DecodeLabs Project 4 specification)
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from engines.preprocessor import Preprocessor
from models.class_labels import CLASS_COLORS, PASCAL_CLASSES

logger = logging.getLogger(__name__)


class ObjectDetectionEngine:
    """
    Full object detection pipeline:
      image → blobFromImage → MobileNet-SSD forward pass
            → confidence filter (≥80%) → bounding box scaling → annotation

    Fulfils all DecodeLabs Project 4 Path-2 requirements:
      ✓ Pre-trained model (MobileNet-SSD / Caffe)
      ✓ Pre-processing via cv2.dnn.blobFromImage (4D blob)
      ✓ 80%+ confidence threshold enforced
      ✓ Clear visual output: labelled bounding boxes with (X, Y, W, H)
    """

    INPUT_SIZE = (300, 300)   # Fixed MobileNet-SSD input resolution

    def __init__(
        self,
        prototxt_path: str,
        caffemodel_path: str,
        confidence_threshold: float = 0.80,
    ) -> None:
        if confidence_threshold < 0.80:
            logger.warning(
                "Threshold %.2f is below the project-specified 80%% minimum.", confidence_threshold
            )
        self.confidence_threshold = confidence_threshold
        self.preprocessor = Preprocessor()
        self.net: Optional[cv2.dnn.Net] = None
        self._load_model(prototxt_path, caffemodel_path)

    # ── model loading ─────────────────────────────────────────────────────────

    def _load_model(self, prototxt: str, caffemodel: str) -> None:
        for path, label in [(prototxt, "prototxt"), (caffemodel, "caffemodel")]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model file not found ({label}): {path}")
        try:
            self.net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
            logger.info("MobileNet-SSD loaded — prototxt=%s, weights=%s", prototxt, caffemodel)
        except cv2.error as exc:
            raise RuntimeError(f"OpenCV failed to load model: {exc}") from exc

    def is_loaded(self) -> bool:
        return self.net is not None

    # ── core inference ────────────────────────────────────────────────────────

    def _forward(self, image: np.ndarray) -> np.ndarray:
        """
        Build blob and run a single forward pass.
        Returns raw detections array of shape (1, 1, 200, 7).
        Each row: [_, class_id, confidence, x_min_norm, y_min_norm, x_max_norm, y_max_norm]
        """
        blob, _ = self.preprocessor.detection_pipeline(image)
        self.net.setInput(blob)
        return self.net.forward()   # shape → (1, 1, N, 7)

    def _scale_boxes(
        self,
        raw: np.ndarray,
        image_shape: Tuple[int, ...],
    ) -> List[Dict[str, Any]]:
        """
        Filter by confidence threshold, then translate normalised [0-1] coordinates
        into pixel-space (X, Y, W, H) bounding boxes.
        """
        h, w = image_shape[:2]
        results: List[Dict[str, Any]] = []

        for i in range(raw.shape[2]):
            confidence = float(raw[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue

            class_id = int(raw[0, 0, i, 1])
            if class_id <= 0 or class_id >= len(PASCAL_CLASSES):
                continue   # skip background (0) and out-of-range ids

            # Normalised → pixel coordinates, clamped to image boundary
            x_min = max(0, int(raw[0, 0, i, 3] * w))
            y_min = max(0, int(raw[0, 0, i, 4] * h))
            x_max = min(w,  int(raw[0, 0, i, 5] * w))
            y_max = min(h,  int(raw[0, 0, i, 6] * h))

            box_w = x_max - x_min
            box_h = y_max - y_min

            # Skip degenerate boxes
            if box_w <= 0 or box_h <= 0:
                continue

            results.append({
                "class_id":       class_id,
                "class_name":     PASCAL_CLASSES[class_id],
                "confidence":     confidence,
                "confidence_pct": round(confidence * 100, 1),
                # (X, Y, W, H) as required by the project spec
                "x":    x_min,
                "y":    y_min,
                "w":    box_w,
                "h":    box_h,
                "x_max": x_max,
                "y_max": y_max,
                "color": CLASS_COLORS[class_id % len(CLASS_COLORS)],
            })

        # Highest confidence first
        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results

    # ── annotation ────────────────────────────────────────────────────────────

    def annotate(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Draw labelled bounding boxes on the image.
        Each box shows:  CLASS_NAME: XX.X%
                         (x, y)  W×H  (bottom-left corner)
        """
        result = image.copy()

        for det in detections:
            x, y      = det["x"],    det["y"]
            xm, ym    = det["x_max"], det["y_max"]
            box_w     = det["w"]
            box_h     = det["h"]
            color     = det["color"]
            conf_pct  = det["confidence_pct"]
            cls_name  = det["class_name"].upper()
            label     = f"{cls_name}: {conf_pct}%"

            # Filled rectangle behind label text
            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2
            )
            cv2.rectangle(
                result,
                (x, y - lh - baseline - 6),
                (x + lw + 6, y),
                color, -1
            )
            # Bounding box outline
            cv2.rectangle(result, (x, y), (xm, ym), color, 2)
            # Label text (white on colour background)
            cv2.putText(result, label, (x + 3, y - baseline - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            # Coordinate annotation at bottom-left of box
            coord = f"({x},{y}) {box_w}x{box_h}"
            cv2.putText(result, coord, (x + 3, ym - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

        return result

    # ── public pipeline ───────────────────────────────────────────────────────

    def pipeline(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Complete detection pipeline:
          image → blob → forward pass → filter (≥80%) → annotate → report

        Returns
        -------
        dict
            annotated_image    : BGR image with labelled bounding boxes
            detections         : list of detection dicts (class, conf, x, y, w, h)
            object_count       : int — total objects above threshold
            classes_detected   : list[str] — unique class names found
            max_confidence     : float (0-1)
            max_confidence_pct : float (0-100)
            passes_threshold   : bool — True if ≥1 detection found
            blob_viz           : uint8 array — first channel of the 4D blob (for UI)
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Instantiate the engine with valid file paths.")

        # 1. Forward pass
        raw = self._forward(image)

        # 2. Filter + scale
        detections = self._scale_boxes(raw, image.shape)

        # 3. Annotate
        annotated = self.annotate(image, detections)

        # 4. Blob visualisation (for UI transparency)
        blob, _ = self.preprocessor.detection_pipeline(image)
        blob_ch = blob[0, 0]   # first channel
        blob_viz = cv2.normalize(blob_ch, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        classes    = list({d["class_name"] for d in detections})
        max_conf   = max((d["confidence"] for d in detections), default=0.0)

        return {
            "annotated_image":    annotated,
            "detections":         detections,
            "object_count":       len(detections),
            "classes_detected":   classes,
            "max_confidence":     max_conf,
            "max_confidence_pct": round(max_conf * 100, 1),
            "passes_threshold":   len(detections) > 0,
            "blob_viz":           blob_viz,
        }
