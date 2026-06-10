"""
app.py
------
VisionAI Pro — DecodeLabs AI Industrial Training Kit | Project 4 (Batch 2026)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unified Image & Text Recognition System

  Path 1 — OCR            : pytesseract · Tesseract LSTM · Otsu thresholding
  Path 2 — Object Detection: OpenCV DNN · MobileNet-SSD · 80%+ confidence filter

Run:
    streamlit run app.py
"""

import os
import sys
import time
import logging
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from engines.ocr_engine import OCREngine, PSM_DESCRIPTIONS
from engines.object_detection import ObjectDetectionEngine
from models.download_models import models_exist, PROTOTXT_PATH, CAFFEMODEL_PATH
from utils.image_utils import (
    pil_to_cv2, cv2_to_pil, bytes_to_cv2, image_to_bytes,
    gray_to_display, get_image_stats, smart_resize,
)
from utils.report_generator import generate_json_report

logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionAI Pro | DecodeLabs",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 55%, #1a1040 100%);
    padding: 1.8rem 2.4rem; border-radius: 14px; margin-bottom: 1.6rem;
    border: 1px solid rgba(255,255,255,0.07);
    box-shadow: 0 8px 40px rgba(0,0,0,0.45);
}
.app-header h1 { font-size: 2rem; font-weight: 700; color: #fff; margin: 0; letter-spacing: -0.5px; }
.app-header .sub { color: rgba(255,255,255,0.55); font-size: 0.82rem; margin-top: 0.3rem; }

/* ── Badges ── */
.badge {
    display: inline-block; padding: 0.18rem 0.7rem; border-radius: 999px;
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.9px;
    margin-right: 0.4rem; margin-top: 0.6rem;
}
.badge-indigo  { background: rgba(99,102,241,0.22); border: 1px solid rgba(99,102,241,0.45); color: #a5b4fc; }
.badge-emerald { background: rgba(16,185,129,0.18); border: 1px solid rgba(16,185,129,0.4);  color: #6ee7b7; }
.badge-amber   { background: rgba(245,158,11,0.18); border: 1px solid rgba(245,158,11,0.4);  color: #fcd34d; }

/* ── Confidence bar ── */
.conf-bar-wrap { background: rgba(255,255,255,0.06); border-radius: 999px; height: 9px; overflow: hidden; margin-top: 0.4rem; }
.conf-bar-fill { height: 100%; border-radius: 999px; }

/* ── Status pill ── */
.pill-pass { display:inline-flex; align-items:center; gap:0.4rem;
    background:rgba(16,185,129,0.14); border:1px solid rgba(16,185,129,0.35);
    color:#34d399; padding:0.35rem 1rem; border-radius:999px; font-size:0.78rem; font-weight:600; }
.pill-fail { display:inline-flex; align-items:center; gap:0.4rem;
    background:rgba(239,68,68,0.14); border:1px solid rgba(239,68,68,0.35);
    color:#f87171; padding:0.35rem 1rem; border-radius:999px; font-size:0.78rem; font-weight:600; }

/* ── Code/text output ── */
.ocr-output {
    font-family:'JetBrains Mono',monospace; font-size:0.8rem;
    background:rgba(0,0,0,0.38); border:1px solid rgba(255,255,255,0.07);
    border-radius:10px; padding:1.1rem 1.2rem; color:#e2e8f0;
    white-space:pre-wrap; word-break:break-word;
    max-height:280px; overflow-y:auto; line-height:1.65;
}

/* ── Step label ── */
.step-lbl { font-size:0.64rem; font-weight:600; text-align:center;
    text-transform:uppercase; letter-spacing:0.9px;
    color:rgba(255,255,255,0.42); margin-top:0.3rem; }

/* ── Landing placeholder ── */
.landing {
    border: 2px dashed rgba(99,102,241,0.22); border-radius: 16px;
    padding: 3.5rem 2rem; text-align: center; margin-top: 1.2rem;
    background: rgba(99,102,241,0.04);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0c1222;
    border-right: 1px solid rgba(255,255,255,0.05);
}

/* ── Streamlit tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem; background: rgba(15,23,42,0.5);
    padding: 0.35rem; border-radius: 10px;
}
.stTabs [data-baseweb="tab"] { border-radius: 7px; padding: 0.45rem 1.4rem; font-size: 0.83rem; }
.stTabs [aria-selected="true"] { background: rgba(99,102,241,0.25) !important; color: #a5b4fc !important; }

/* ── Images ── */
div[data-testid="stImage"] img {
    border-radius: 8px; border: 1px solid rgba(255,255,255,0.07);
}

/* ── Expander ── */
div[data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    background: rgba(15,23,42,0.4) !important;
}

/* ── Info/warning ── */
div[data-testid="stAlert"] { border-radius: 10px !important; }

/* ── Metric ── */
div[data-testid="metric-container"] {
    background: rgba(15,23,42,0.7);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px; padding: 0.8rem 1rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED ENGINE LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _ocr_engine(lang: str) -> OCREngine:
    return OCREngine(language=lang)


@st.cache_resource(show_spinner=False)
def _det_engine(threshold: float) -> Optional[ObjectDetectionEngine]:
    if not models_exist():
        return None
    try:
        return ObjectDetectionEngine(PROTOTXT_PATH, CAFFEMODEL_PATH, threshold)
    except Exception as exc:
        st.error(f"Engine load failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _conf_color(v: float) -> str:
    if v >= 90: return "#10b981"
    if v >= 80: return "#f59e0b"
    if v >= 60: return "#f97316"
    return "#ef4444"


def render_conf_bar(value: float, label: str = "Confidence") -> None:
    color = _conf_color(value)
    st.markdown(f"""
    <div style="margin-bottom:.55rem;">
      <div style="display:flex;justify-content:space-between;margin-bottom:.28rem;">
        <span style="font-size:.76rem;color:rgba(255,255,255,.55);">{label}</span>
        <span style="font-size:.76rem;font-weight:700;color:{color};">{value:.1f}%</span>
      </div>
      <div class="conf-bar-wrap">
        <div class="conf-bar-fill" style="width:{min(value,100):.1f}%;background:{color};"></div>
      </div>
    </div>""", unsafe_allow_html=True)


def render_status(passes: bool) -> None:
    if passes:
        st.markdown('<span class="pill-pass">✓ PASSES 80% THRESHOLD</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill-fail">✗ BELOW 80% THRESHOLD</span>', unsafe_allow_html=True)


def show_preprocessing_steps(steps: dict) -> None:
    """Horizontal strip of all 5 OCR preprocessing steps."""
    keys   = ["original", "grayscale", "gaussian_blur", "deskewed", "thresholded", "morphological"]
    labels = ["① Original", "② Grayscale", "③ Gaussian Blur", "④ Deskewed", "⑤ Thresholded", "⑥ Morph. Enhance"]

    angle = steps.get("deskew_angle", 0.0)
    header = "🔬 Preprocessing Pipeline"
    if abs(angle) > 0.5:
        header += f"  *(deskew corrected {angle:+.1f}°)*"

    with st.expander(header, expanded=False):
        cols = st.columns(len(keys))
        for col, key, lbl in zip(cols, keys, labels):
            with col:
                if key in steps and isinstance(steps[key], np.ndarray):
                    img = gray_to_display(steps[key])
                    st.image(cv2_to_pil(img), use_column_width=True)
                st.markdown(f'<p class="step-lbl">{lbl}</p>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("""
        <div style="padding:1rem 0 1.4rem;border-bottom:1px solid rgba(255,255,255,0.07);">
          <div style="font-size:1.25rem;font-weight:700;color:#fff;letter-spacing:-0.3px;">
            Vision<span style="color:#818cf8;">AI</span> Pro
          </div>
          <div style="font-size:.68rem;color:rgba(255,255,255,.3);margin-top:.25rem;">
            DecodeLabs · Batch 2026 · Project 4
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown('<p style="font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:1.1px;color:rgba(255,255,255,.4);">⚙ MODE</p>', unsafe_allow_html=True)
        mode = st.radio(
            "Recognition Mode",
            ["🔤 Path 1 — OCR", "📦 Path 2 — Object Detection"],
            label_visibility="collapsed",
        )

        cfg: dict = {"mode": mode}
        st.markdown("---")

        if "OCR" in mode:
            st.markdown('<p style="font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:1.1px;color:rgba(255,255,255,.4);">OCR PARAMETERS</p>', unsafe_allow_html=True)
            cfg["psm"] = st.selectbox(
                "Page Segmentation Mode",
                list(PSM_DESCRIPTIONS.keys()),
                format_func=lambda x: f"PSM {x} — {PSM_DESCRIPTIONS[x]}",
                help="Controls how Tesseract segments the image into text regions",
            )
            cfg["lang"] = st.selectbox(
                "Language", ["eng", "eng+hin", "eng+chi_sim"], index=0
            )
            cfg["apply_deskew"] = st.checkbox("Deskewing correction", value=True)
            cfg["apply_morph"]  = st.checkbox("Morphological enhancement", value=True)
            cfg["blur_note"]    = st.checkbox("Show blur kernel = 3", value=True, disabled=True)

        else:
            st.markdown('<p style="font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:1.1px;color:rgba(255,255,255,.4);">DETECTION PARAMETERS</p>', unsafe_allow_html=True)
            pct = st.slider("Confidence Threshold (%)", 50, 99, 80, 1,
                            help="Detections below this are discarded (project minimum: 80%)")
            if pct < 80:
                st.warning("⚠ Project spec requires minimum **80%**.")
            cfg["conf_threshold"] = pct / 100.0

        st.markdown("---")
        st.markdown("""
        <p style="font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:1.1px;color:rgba(255,255,255,.4);">ℹ PROJECT 4 CHECKLIST</p>
        <div style="font-size:.73rem;color:rgba(255,255,255,.38);line-height:1.8;">
          ✅ Pre-trained model integration<br>
          ✅ Recognition on sample input<br>
          ✅ Clear visual output<br>
          ✅ ≥80% confidence validation<br>
          ✅ Pre-processing pipeline<br>
          ✅ Export (JSON + annotated image)<br>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style="font-size:.68rem;color:rgba(255,255,255,.25);line-height:1.7;">
          <b style="color:rgba(255,255,255,.4);">Stack:</b><br>
          Python · OpenCV · pytesseract<br>
          MobileNet-SSD · Streamlit
        </div>
        """, unsafe_allow_html=True)

    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# OCR RESULTS
# ─────────────────────────────────────────────────────────────────────────────
def show_ocr_results(result: dict, original: np.ndarray, fname: str) -> None:
    st.markdown("---")
    st.markdown("### 📊 OCR Analysis Results")

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Confidence", f"{result['confidence']:.1f}%")
    c2.metric("Words Detected",     result["word_count"])
    c3.metric("High-Conf Words",    result["high_confidence_words"])
    c4.metric("PSM Mode",           f"PSM {result['psm_used']}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Status + bar
    cs, cb = st.columns([1, 3])
    with cs: render_status(result["passes_threshold"])
    with cb: render_conf_bar(result["confidence"], "Recognition confidence")

    st.markdown("<br>", unsafe_allow_html=True)

    # Side-by-side images
    ci, ca = st.columns(2)
    with ci:
        st.markdown("**📷 Original Image**")
        st.image(cv2_to_pil(original), use_column_width=True)
    with ca:
        st.markdown("**🎯 Annotated Output**  *(🟢 ≥80% · 🔴 <80%)*")
        st.image(cv2_to_pil(result["annotated_image"]), use_column_width=True)

    # Preprocessing pipeline
    show_preprocessing_steps(result["preprocessing_steps"])

    # Extracted text
    st.markdown("**📝 Extracted Text**")
    text = result["text"] or "(No text detected — try adjusting PSM or enabling deskewing)"
    st.markdown(f'<div class="ocr-output">{text}</div>', unsafe_allow_html=True)

    # Word-level table
    if not result["word_data"].empty:
        with st.expander("📋 Word-Level Confidence Table", expanded=False):
            keep = [c for c in ["text","conf","left","top","width","height"]
                    if c in result["word_data"].columns]
            df = result["word_data"][keep].copy().round({"conf": 1})
            st.dataframe(
                df.style.background_gradient(subset=["conf"], cmap="RdYlGn", vmin=0, vmax=100),
                use_container_width=True, height=230,
            )

    # Export
    st.markdown("---")
    st.markdown("### 📥 Export")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button("⬇ JSON Report",
            generate_json_report("OCR", result, fname),
            f"visionai_ocr_{fname.rsplit('.',1)[0]}.json",
            "application/json", use_container_width=True)
    with e2:
        st.download_button("⬇ Annotated Image",
            image_to_bytes(result["annotated_image"]),
            f"visionai_annotated_{fname}", "image/png", use_container_width=True)
    with e3:
        if result["text"]:
            st.download_button("⬇ Plain Text (.txt)",
                result["text"].encode(), f"visionai_text_{fname.rsplit('.',1)[0]}.txt",
                "text/plain", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION RESULTS
# ─────────────────────────────────────────────────────────────────────────────
def show_detection_results(result: dict, original: np.ndarray, fname: str) -> None:
    st.markdown("---")
    st.markdown("### 📊 Object Detection Results")

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Objects Detected", result["object_count"])
    c2.metric("Unique Classes",   len(result["classes_detected"]))
    c3.metric("Peak Confidence",  f"{result['max_confidence_pct']}%")
    c4.metric("Threshold",        "80%")

    st.markdown("<br>", unsafe_allow_html=True)

    cs, cb = st.columns([1, 3])
    with cs: render_status(result["passes_threshold"])
    with cb:
        if result["max_confidence"] > 0:
            render_conf_bar(result["max_confidence_pct"], "Peak detection confidence")

    st.markdown("<br>", unsafe_allow_html=True)

    # Images
    ci, ca = st.columns(2)
    with ci:
        st.markdown("**📷 Original Image**")
        st.image(cv2_to_pil(original), use_column_width=True)
    with ca:
        st.markdown("**🎯 Detected Objects**  *(≥80% confidence only)*")
        st.image(cv2_to_pil(result["annotated_image"]), use_column_width=True)

    # Per-detection confidence bars + table
    if result["detections"]:
        with st.expander("📋 Bounding Box Details — (X, Y, W, H)", expanded=True):
            rows = [{"Class": d["class_name"].upper(),
                     "Confidence (%)": d["confidence_pct"],
                     "X": d["x"], "Y": d["y"],
                     "W": d["w"], "H": d["h"]}
                    for d in result["detections"]]
            df = pd.DataFrame(rows)
            st.dataframe(
                df.style.background_gradient(subset=["Confidence (%)"], cmap="RdYlGn", vmin=0, vmax=100),
                use_container_width=True, height=200,
            )

        st.markdown("**Per-Detection Confidence:**")
        for det in result["detections"]:
            render_conf_bar(det["confidence_pct"],
                            f"{det['class_name'].capitalize()}  (x={det['x']}, y={det['y']}, w={det['w']}, h={det['h']})")
    else:
        st.info("No objects detected above 80% threshold. Try a different image or lower the slider.")

    # Blob visualisation
    with st.expander("🔬 Blob Visualisation — 4D MobileNet-SSD Input (300×300)", expanded=False):
        col_b, col_info = st.columns([1, 2])
        with col_b:
            st.image(result["blob_viz"], caption="First channel of blobFromImage()", width=260)
        with col_info:
            st.markdown("""
            **What this shows:**  The image after `cv2.dnn.blobFromImage()` —
            resized to **300×300**, pixels normalised by **scalefactor = 1/127.5**,
            mean-subtracted (**127.5 per channel**), channel order swapped BGR → RGB.

            This 4D tensor (shape `1 × 3 × 300 × 300`) is fed directly into the
            MobileNet-SSD network as its only input.
            """)

    # Export
    st.markdown("---")
    st.markdown("### 📥 Export")
    e1, e2 = st.columns(2)
    with e1:
        st.download_button("⬇ JSON Report",
            generate_json_report("Object Detection", result, fname),
            f"visionai_detection_{fname.rsplit('.',1)[0]}.json",
            "application/json", use_container_width=True)
    with e2:
        st.download_button("⬇ Annotated Image",
            image_to_bytes(result["annotated_image"]),
            f"visionai_detected_{fname}", "image/png", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE IMAGE GENERATORS
# ─────────────────────────────────────────────────────────────────────────────
def _make_ocr_sample() -> np.ndarray:
    """Synthetic invoice image with a slight skew to demonstrate deskewing."""
    img = np.full((420, 720, 3), 246, dtype=np.uint8)

    content = [
        ("INVOICE  #0042",               (50, 65),  1.15, 2),
        ("Date  :  2024-01-15",           (50, 115), 0.68, 1),
        ("Item  :  Server Rack Unit",     (50, 155), 0.68, 1),
        ("Quantity : 1   Unit Price : $499.00", (50, 195), 0.65, 1),
        ("━" * 45,                        (50, 230), 0.5,  1),
        ("Subtotal :   $499.00",          (50, 268), 0.68, 1),
        ("Tax (8%) :    $39.92",          (50, 305), 0.68, 1),
        ("━" * 45,                        (50, 335), 0.5,  1),
        ("TOTAL    :  $538.92",           (50, 378), 1.0,  2),
        ("Thank you for your business!",  (50, 415), 0.55, 1),
    ]
    for text, pos, scale, thick in content:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (28, 28, 28), thick, cv2.LINE_AA)

    # Slight skew to showcase deskewing
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 2.8, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(246, 246, 246))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    cfg = render_sidebar()

    # ── App header ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="app-header">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;">
        <div>
          <h1>🧠 VisionAI Pro</h1>
          <div class="sub">
            Unified Image &amp; Text Recognition System &nbsp;·&nbsp;
            DecodeLabs AI Industrial Training Kit &nbsp;·&nbsp; Batch 2026
          </div>
        </div>
        <div>
          <span class="badge badge-indigo">Project 4</span>
          <span class="badge badge-emerald">Path 1 — OCR</span>
          <span class="badge badge-amber">Path 2 — Object Detection</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload ────────────────────────────────────────────────────────────────
    st.markdown("### 📤 Upload Image")
    uploaded = st.file_uploader(
        "Drag & drop or browse",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        help="JPG · PNG · BMP · TIFF · WebP  —  max 50 MB",
        label_visibility="collapsed",
    )

    col_s1, col_s2, _ = st.columns([1, 1, 5])
    use_ocr_sample = col_s1.button("📄 OCR Sample",  use_container_width=True)
    use_det_hint   = col_s2.button("📷 Detection Tips", use_container_width=True)

    if use_det_hint:
        st.info(
            "**For object detection**, upload a real photo containing people, "
            "cars, bicycles, animals, chairs, bottles, etc. "
            "The model is trained on 20 PASCAL VOC classes."
        )

    # ── Resolve image ─────────────────────────────────────────────────────────
    image_cv2: Optional[np.ndarray] = None
    fname = "image.png"

    if uploaded is not None:
        raw = uploaded.read()
        image_cv2 = bytes_to_cv2(raw)
        fname = uploaded.name
        if image_cv2 is None:
            st.error("Could not decode the uploaded file. Please try a different image.")
            return

    elif use_ocr_sample:
        image_cv2 = _make_ocr_sample()
        fname = "sample_invoice.png"
        st.info("📄 Synthetic invoice image loaded. Tesseract PSM 11 works well for this layout.")

    # ── Main processing area ──────────────────────────────────────────────────
    if image_cv2 is not None:
        # Prevent huge images from slowing the UI
        image_cv2 = smart_resize(image_cv2, max_w=1400, max_h=1050)

        stats = get_image_stats(image_cv2)
        st.markdown(
            f'<div style="font-size:.71rem;color:rgba(255,255,255,.3);margin-bottom:1.1rem;">'
            f'📐 {stats["width"]}×{stats["height"]} px &nbsp;·&nbsp; '
            f'{stats["channels"]} channel(s) &nbsp;·&nbsp; '
            f'{stats["total_pixels"]} pixels &nbsp;·&nbsp; '
            f'{stats["size_mb"]} MB in memory'
            f'</div>', unsafe_allow_html=True
        )

        mode = cfg["mode"]

        # ── PATH 1 — OCR ──────────────────────────────────────────────────────
        if "OCR" in mode:
            if st.button("🚀 Run OCR Pipeline", type="primary"):
                with st.spinner("Running OCR pipeline …"):
                    try:
                        engine = _ocr_engine(cfg.get("lang", "eng"))
                        t0 = time.perf_counter()
                        result = engine.pipeline(
                            image_cv2,
                            psm=cfg.get("psm", 3),
                            apply_deskew=cfg.get("apply_deskew", True),
                            apply_morph=cfg.get("apply_morph", True),
                        )
                        elapsed = time.perf_counter() - t0
                        st.success(f"✓ Pipeline completed in **{elapsed:.2f} s**")
                        show_ocr_results(result, image_cv2, fname)

                    except Exception as exc:
                        st.error(f"**OCR Error:** {exc}")
                        with st.expander("Troubleshooting"):
                            st.markdown("""
**Linux / macOS:**
```bash
sudo apt install tesseract-ocr    # Ubuntu/Debian
brew install tesseract            # macOS
```
**Windows:**
Download the installer from https://github.com/UB-Mannheim/tesseract/wiki
then set the path in the sidebar.
                            """)

        # ── PATH 2 — Object Detection ─────────────────────────────────────────
        else:
            if not models_exist():
                st.warning("""
**⚠ MobileNet-SSD model files not found.**

Run the downloader once before launching:
```bash
python models/download_models.py
```
Then restart the app. The files (~23 MB total) will be saved in `models/`.
                """)
            else:
                if st.button("🚀 Run Object Detection", type="primary"):
                    with st.spinner("Running detection pipeline …"):
                        try:
                            thresh = cfg.get("conf_threshold", 0.80)
                            engine = _det_engine(thresh)
                            if engine is None:
                                st.error("Failed to load detection engine — check model files.")
                                return
                            t0 = time.perf_counter()
                            result = engine.pipeline(image_cv2)
                            elapsed = time.perf_counter() - t0
                            st.success(f"✓ Pipeline completed in **{elapsed:.2f} s**")
                            show_detection_results(result, image_cv2, fname)

                        except Exception as exc:
                            st.error(f"**Detection Error:** {exc}")

    else:
        # ── Landing state (no image yet) ──────────────────────────────────────
        st.markdown("""
        <div class="landing">
          <div style="font-size:3rem;margin-bottom:.8rem;">🧠</div>
          <div style="font-size:1.05rem;font-weight:600;color:rgba(255,255,255,.7);margin-bottom:.6rem;">
            Ready for Visual Intelligence
          </div>
          <div style="font-size:.8rem;color:rgba(255,255,255,.33);max-width:460px;margin:0 auto;line-height:1.75;">
            Upload an image above (or try the OCR sample), then hit <b style="color:rgba(255,255,255,.55);">Run</b>.<br><br>
            <b style="color:rgba(255,255,255,.5);">Path 1 — OCR:</b> Documents, invoices, receipts, book pages, signs<br>
            <b style="color:rgba(255,255,255,.5);">Path 2 — Detection:</b> People, vehicles, animals, furniture (20 PASCAL classes)
          </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
