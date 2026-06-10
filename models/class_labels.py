"""
class_labels.py
---------------
PASCAL VOC 2007+2012 class labels for MobileNet-SSD.
21 classes (including background). Model trained on these exact labels.
"""

PASCAL_CLASSES = [
    "background",   # 0  — never shown
    "aeroplane",    # 1
    "bicycle",      # 2
    "bird",         # 3
    "boat",         # 4
    "bottle",       # 5
    "bus",          # 6
    "car",          # 7
    "cat",          # 8
    "chair",        # 9
    "cow",          # 10
    "diningtable",  # 11
    "dog",          # 12
    "horse",        # 13
    "motorbike",    # 14
    "person",       # 15
    "pottedplant",  # 16
    "sheep",        # 17
    "sofa",         # 18
    "train",        # 19
    "tvmonitor",    # 20
]

# Visually distinct BGR colors — one per class
CLASS_COLORS = [
    (  0,   0,   0),   # background  → black
    (128,   0,   0),   # aeroplane   → dark navy
    (  0, 200,  80),   # bicycle     → green
    (255, 140,   0),   # bird        → orange
    (  0,   0, 200),   # boat        → blue
    (200,   0, 200),   # bottle      → purple
    ( 30, 180, 255),   # bus         → sky blue
    (  0, 128, 255),   # car         → cobalt
    (255,  60,  60),   # cat         → coral
    (  0, 200, 200),   # chair       → teal
    (180, 105, 255),   # cow         → violet
    ( 60, 200, 120),   # diningtable → mint
    (255,  80, 180),   # dog         → pink
    (  0, 165, 255),   # horse       → amber-blue
    (180,  50,  50),   # motorbike   → brick
    ( 50, 220,  50),   # person      → lime green
    (255, 215,   0),   # pottedplant → gold
    (160,  82,  45),   # sheep       → brown
    (220, 100, 255),   # sofa        → lavender
    ( 20,  80, 200),   # train       → royal blue
    ( 50, 200, 255),   # tvmonitor   → cyan
]
