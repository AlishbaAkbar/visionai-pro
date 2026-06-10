# 🧠 VisionAI Pro

> **DecodeLabs AI Industrial Training Kit — Project 4 (Batch 2026)**  
> Unified Image & Text Recognition System · Optional Mastery Phase

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square&logo=opencv)](https://opencv.org)
[![Tesseract](https://img.shields.io/badge/Tesseract-5.x-orange?style=flat-square)](https://github.com/tesseract-ocr)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)](LICENSE)

---

## 📌 What This Is

VisionAI Pro is a **production-grade** unified vision intelligence application that implements both recognition paths required by DecodeLabs Project 4:

| Path | Technology | Task |
|------|-----------|------|
| **Path 1 — OCR** | pytesseract · Tesseract LSTM · Otsu's Method | Extract machine-readable text from any image |
| **Path 2 — Object Detection** | OpenCV DNN · MobileNet-SSD · PASCAL VOC | Detect and locate 20 object classes with bounding boxes |

Both paths enforce the **80% confidence threshold** mandated by the project specification.

---

## 🏆 Project 4 — Validation Checklist

| Requirement | Status |
|---|---|
| ✅ Pre-trained model integration (Tesseract + MobileNet-SSD) | **Done** |
| ✅ Recognition performed on sample input | **Done** |
| ✅ Clear visual output (annotated image + text) | **Done** |
| ✅ ≥ 80% confidence threshold enforced | **Done** |
| ✅ Pre-processing pipeline (grayscale → blur → deskew → threshold → morph) | **Done** |
| ✅ Bounding box (X, Y, W, H) coordinates displayed | **Done** |
| ✅ JSON report export | **Done** |
| ✅ Downloadable annotated image | **Done** |

---

## 🏗 Architecture

```
visionai_pro/
│
├── app.py                          ← Streamlit UI (single-file entrypoint)
│
├── engines/
│   ├── preprocessor.py             ← Full image preprocessing pipeline
│   │     grayscale → gaussian blur → deskew → adaptive threshold → morphology
│   ├── ocr_engine.py               ← Tesseract OCR (PSM 3/6/7/11 + word-level conf)
│   └── object_detection.py         ← MobileNet-SSD via cv2.dnn (80% filter)
│
├── models/
│   ├── class_labels.py             ← PASCAL VOC 20-class labels + BGR colours
│   ├── download_models.py          ← Auto-downloader for .prototxt / .caffemodel
│   ├── MobileNetSSD_deploy.prototxt      (downloaded)
│   └── MobileNetSSD_deploy.caffemodel    (downloaded, ~23 MB)
│
├── utils/
│   ├── image_utils.py              ← PIL↔CV2 conversion, resize, stats
│   └── report_generator.py         ← JSON report builder
│
├── .streamlit/
│   └── config.toml                 ← Dark professional theme
│
├── requirements.txt
└── README.md
```

---

## ⚙ Tech Stack & Key Concepts

### Path 1 — OCR Pipeline
```
Raw Image
    │
    ▼  cv2.cvtColor(BGR → GRAY)
Grayscale                          ← collapses 3D matrix to 1D intensity
    │
    ▼  cv2.GaussianBlur(kernel=3)
Denoised                           ← eliminates micro-imperfections
    │
    ▼  cv2.minAreaRect + warpAffine
Deskewed                           ← snaps tilted text to horizontal baseline
    │
    ▼  cv2.threshold (Otsu's Method)
Binary                             ← forces every pixel to BLACK or WHITE
    │
    ▼  cv2.morphologyEx (CLOSE)
Enhanced                           ← fills holes inside characters
    │
    ▼  pytesseract (OEM 3 — LSTM)
Text + Confidence                  ← word-level confidence scores
    │
    ▼  colour-coded bounding boxes
Annotated Output                   ← 🟢 ≥80%  🔴 <80%
```

### Path 2 — Object Detection Pipeline
```
Raw Image
    │
    ▼  cv2.dnn.blobFromImage
4D Blob (1×3×300×300)              ← scalefactor=1/127.5, mean=127.5
    │
    ▼  net.forward()  [MobileNet-SSD]
Raw Detections (1×1×200×7)
    │
    ▼  confidence >= 0.80 filter
Filtered Detections
    │
    ▼  normalised → pixel coords
(X, Y, W, H) Bounding Boxes
    │
    ▼  cv2.rectangle + cv2.putText
Annotated Output                   ← class label + confidence per box
```

### Transfer Learning — MobileNet-SSD
- **Base model**: MobileNet v3 trained on **ImageNet** (millions of images)
- **Backbone**: Depthwise separable convolutions — fast on edge devices
- **Head**: SSD (Single Shot Detector) — single forward pass, no RPN overhead
- **Output**: Normalised `(x_min, y_min, x_max, y_max)` + class probabilities via **Softmax**
- **Classes**: 20 PASCAL VOC classes (person, car, bicycle, dog, cat, ...)

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/visionai-pro.git
cd visionai-pro

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Install Tesseract OCR Engine
```bash
# Ubuntu / Debian
sudo apt update && sudo apt install tesseract-ocr -y

# macOS
brew install tesseract

# Windows
# Download installer: https://github.com/UB-Mannheim/tesseract/wiki
# Default install path: C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 3. Download MobileNet-SSD Weights (for Object Detection)
```bash
python models/download_models.py
```
Downloads two files into `models/`:
- `MobileNetSSD_deploy.prototxt` (~29 KB)
- `MobileNetSSD_deploy.caffemodel` (~23 MB)

### 4. Launch
```bash
streamlit run app.py
```
Open → **http://localhost:8501**

---

## 🌐 Deploy to Streamlit Cloud (Free — Great for LinkedIn!)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New App → point to `app.py`
3. Add a secret if needed (none required for base app)
4. **Your live URL** → paste it on LinkedIn / resume

> **Note:** For cloud deployment, Object Detection requires the `.caffemodel` file committed to the repo (or fetched via `download_models.py` on startup). OCR requires Tesseract to be installed in the cloud environment — add `packages.txt` with `tesseract-ocr` for Streamlit Cloud.

**`packages.txt`** (create this for Streamlit Cloud):
```
tesseract-ocr
```

---

## 📋 PSM Mode Guide

| PSM | Best For |
|-----|----------|
| `3` | Varied layouts (default — use when unsure) |
| `6` | Single uniform text block (book pages, articles) |
| `7` | Single text line (number plates, headers) |
| `11` | Sparse/scattered text (invoices, receipts, forms) |

---

## 🎯 Detected Object Classes (Path 2)

`aeroplane` · `bicycle` · `bird` · `boat` · `bottle` · `bus` · `car` · `cat`  
`chair` · `cow` · `diningtable` · `dog` · `horse` · `motorbike` · `person`  
`pottedplant` · `sheep` · `sofa` · `train` · `tvmonitor`

---

## 📸 What to Show on LinkedIn

1. **Screenshot the annotated OCR output** — colour-coded word confidence boxes on a document
2. **Screenshot the object detection output** — labelled bounding boxes with (X,Y,W,H) on a real photo
3. **Screenshot the preprocessing pipeline strip** — all 6 steps from raw to binary
4. **Deploy to Streamlit Cloud** and include the live link in your post

**Suggested LinkedIn caption:**
> Built a unified AI vision system (OCR + Real-time Object Detection) as part of my DecodeLabs AI internship. Implements the full pipeline: image pre-processing → MobileNet-SSD / Tesseract LSTM inference → confidence filtering → visual output. Live demo → [your-streamlit-url]

---

## 🧑‍💻 Author

Built for **DecodeLabs AI Industrial Training Kit — Project 4, Batch 2026**

---

## 📄 License

MIT — free to use, modify, and showcase.
