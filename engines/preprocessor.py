"""
preprocessor.py
---------------
Systematic image preprocessing pipeline for VisionAI Pro.

OCR Pipeline:   Raw Image → Grayscale → Gaussian Blur → Deskew → Adaptive Thresholding → Morphological Enhancement
Detection Pipeline: Raw Image → blobFromImage (300×300, mean-subtracted, normalized)
"""

import cv2
import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    All preprocessing steps required by both the OCR and Object Detection engines.
    Each method returns the processed image so steps can be composed.
    ocr_pipeline() returns a dict of intermediate images for UI visualization.
    """

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Collapse the 3D RGB matrix into a 1D intensity matrix. Removes distracting color data."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image  # already grayscale

    @staticmethod
    def denoise(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Gaussian Blur — smooths the image to eliminate micro-imperfections and artifact noise.
        kernel_size must be odd.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def deskew(image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Calculates rotation angle to snap tilted text back to a perfect horizontal baseline.
        Returns (corrected_image, angle_degrees).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

        # Invert so text pixels are white (required by minAreaRect)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(binary > 0))

        if len(coords) < 10:
            return image, 0.0

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        # Only apply correction for angles larger than 0.5° (avoids unnecessary warping)
        if abs(angle) < 0.5:
            return image, angle

        (h, w) = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        corrected = cv2.warpAffine(image, M, (w, h),
                                   flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        return corrected, angle

    @staticmethod
    def adaptive_threshold(image: np.ndarray) -> np.ndarray:
        """
        Otsu's Method — forces every pixel to choose a side.
        Converts grayscale into pure binary (black/white) for maximum character contrast.
        IF pixel_intensity >= cutoff → 255 (White)
        IF pixel_intensity <  cutoff → 0   (Black)
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    @staticmethod
    def morphological_enhance(image: np.ndarray, operation: str = "close") -> np.ndarray:
        """
        Morphological operations for final cleanup.
        'close' → fills small holes inside characters
        'open'  → removes isolated noise specks
        """
        kernel = np.ones((2, 2), np.uint8)
        ops = {
            "close": cv2.MORPH_CLOSE,
            "open": cv2.MORPH_OPEN,
            "dilate": cv2.MORPH_DILATE,
            "erode": cv2.MORPH_ERODE,
        }
        return cv2.morphologyEx(image, ops.get(operation, cv2.MORPH_CLOSE), kernel)

    def ocr_pipeline(
        self,
        image: np.ndarray,
        apply_deskew: bool = True,
        blur_kernel: int = 3,
        apply_morph: bool = True,
    ) -> Dict[str, object]:
        """
        Full OCR preprocessing pipeline.
        Returns a dict: {step_name: step_image} for visualization + metadata.
        """
        steps: Dict[str, object] = {"original": image.copy()}

        # Step 1 — Grayscale
        gray = self.to_grayscale(image)
        steps["grayscale"] = gray.copy()

        # Step 2 — Gaussian Blur
        blurred = self.denoise(gray, kernel_size=blur_kernel)
        steps["gaussian_blur"] = blurred.copy()

        # Step 3 — Deskew
        angle = 0.0
        if apply_deskew:
            deskewed, angle = self.deskew(blurred)
        else:
            deskewed = blurred
        steps["deskewed"] = deskewed.copy()
        steps["deskew_angle"] = angle

        # Step 4 — Adaptive Thresholding (Otsu's Method)
        binary = self.adaptive_threshold(deskewed)
        steps["thresholded"] = binary.copy()

        # Step 5 — Morphological Enhancement
        if apply_morph:
            final = self.morphological_enhance(binary, "close")
        else:
            final = binary
        steps["morphological"] = final.copy()

        steps["final"] = final
        return steps

    def detection_pipeline(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocessing for MobileNet-SSD.
        Constructs a 4D blob (blobFromImage):
          - scalefactor = 1/127.5  (normalize 0-255 → ~±1)
          - size        = (300, 300)
          - mean        = 127.5 per channel (mean subtraction)
        Returns (blob, original_image).
        """
        original = image.copy()
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1 / 127.5,
            size=(300, 300),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )
        return blob, original
