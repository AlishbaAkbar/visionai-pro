"""
download_models.py
------------------
Auto-downloader for MobileNet-SSD model weights.
Run once before launching the app:

    python models/download_models.py

Downloads:
    MobileNetSSD_deploy.prototxt   (~29 KB)  — architecture definition
    MobileNetSSD_deploy.caffemodel (~23 MB)  — pre-trained weights (PASCAL VOC)
"""

import os
import sys
import logging
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── File locations ────────────────────────────────────────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))

PROTOTXT_PATH    = os.path.join(_DIR, "MobileNetSSD_deploy.prototxt")
CAFFEMODEL_PATH  = os.path.join(_DIR, "MobileNetSSD_deploy.caffemodel")

# ── Download sources (two mirrors each for reliability) ───────────────────────
_PROTOTXT_URLS = [
    "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt",
    "https://raw.githubusercontent.com/nikmart/pi-object-detection/master/MobileNetSSD_deploy.prototxt",
]
_CAFFEMODEL_URLS = [
    "https://github.com/djmv/MobilNet_SSD_opencv/raw/master/MobileNetSSD_deploy.caffemodel",
    "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel",
]


def _download(urls: list[str], dest: str, label: str) -> bool:
    """Try each URL in order; return True on first success."""
    for url in urls:
        try:
            print(f"  → Trying: {url.split('/')[2]}...")
            resp = requests.get(url, stream=True, timeout=90)
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f, tqdm(
                desc=f"  {label:12s}",
                total=total,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
                colour="green",
            ) as bar:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
            size_kb = os.path.getsize(dest) / 1024
            print(f"  ✓ Saved  : {dest}  ({size_kb:.0f} KB)")
            return True
        except Exception as exc:
            print(f"  ✗ Failed : {exc}")
            if os.path.exists(dest):
                os.remove(dest)   # remove partial download
    return False


def models_exist() -> bool:
    """Return True if both model files are present on disk."""
    return os.path.isfile(PROTOTXT_PATH) and os.path.isfile(CAFFEMODEL_PATH)


def download_models(force: bool = False) -> bool:
    """
    Download model files if missing (or forced).
    Returns True on success.
    """
    if models_exist() and not force:
        print("✓ Model files already present — skipping download.")
        print(f"  {PROTOTXT_PATH}")
        print(f"  {CAFFEMODEL_PATH}")
        return True

    print("=" * 60)
    print("  VisionAI Pro — MobileNet-SSD Model Downloader")
    print("=" * 60)
    ok = True

    # Prototxt
    if not os.path.isfile(PROTOTXT_PATH) or force:
        print("\n[1/2] Downloading prototxt (architecture)...")
        ok &= _download(_PROTOTXT_URLS, PROTOTXT_PATH, "Prototxt")
    else:
        print("[1/2] Prototxt already present ✓")

    # Caffemodel
    if not os.path.isfile(CAFFEMODEL_PATH) or force:
        print("\n[2/2] Downloading caffemodel weights (~23 MB)...")
        ok &= _download(_CAFFEMODEL_URLS, CAFFEMODEL_PATH, "Caffemodel")
    else:
        print("[2/2] Caffemodel already present ✓")

    print("\n" + "=" * 60)
    if ok:
        print("  ✓ All model files ready. You can now launch the app.")
    else:
        print("  ✗ Some downloads failed. Check your internet connection.")
        print("    Alternatively, place the files manually in: models/")
    print("=" * 60)
    return ok


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    force = "--force" in sys.argv
    success = download_models(force=force)
    sys.exit(0 if success else 1)
