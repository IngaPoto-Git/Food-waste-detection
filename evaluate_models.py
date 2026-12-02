#!/usr/bin/env python3
"""
==============================================================================
 THREE-WAY MODEL COMPARISON  (Term 3 Ablation Study)
 Food Waste Detection - Inga Poto (3936071)
==============================================================================
 Uses the BACKEND's own EfficientNetModel + the SAME ONNX weights.
 Handles SEGMENTATION-format labels (polygons) by converting each polygon
 to a bounding box (min/max of the points).

 Compares:  YOLOv11-only  |  EfficientNet-only  |  Ensemble
 Matches by CLASS NAME, scores only the classes shared by both models.
 Requires the Docker backend running:  docker compose up  (first tab)
==============================================================================
"""
import os, sys, glob, csv
import numpy as np
import cv2
import yaml, requests

# ---- 1. CONFIG ----
PROJECT   = os.path.expanduser("~/Food-Waste-Detection-using-YOLOv11")
TEST_DIR  = os.path.expanduser("~/Downloads/retrain/test")
DATA_YAML = os.path.expanduser("~/Downloads/retrain/data.yaml")
BACKEND   = os.path.join(PROJECT, "restapi", "server")
ONNX_PATH = os.path.join(BACKEND, "efficientnet", "weights", "efficientnet_food_model.onnx")
YOLO_API  = "http://localhost:8000/api/detect"
IOU_MATCH = 0.5
CONF_THRESHOLD = 0.70

# ---- 2. IMPORT BACKEND EFFICIENTNET ----
sys.path.insert(0, BACKEND)
sys.path.insert(0, os.path.join(BACKEND, "efficientnet"))
from efficientnet.efficientnet_model import EfficientNetModel

# ---- 3. YOLO CLASS NAMES ----
with open(DATA_YAML) as f:
    ydata = yaml.safe_load(f)
YOLO_NAMES = ydata['names']
if isinstance(YOLO_NAMES, dict):
    YOLO_NAMES = [YOLO_NAMES[i] for i in range(len(YOLO_NAMES))]

# ---- 4. LOAD EFFICIENTNET ----
print("Loading EfficientNet (backend model + weights)...")
efn = EfficientNetModel(model_path=ONNX_PATH)
EFN_NAMES = [efn.CLASS_NAMES[i] for i in range(len(efn.CLASS_NAMES))]
SHARED = sorted(set(EFN_NAMES) & set(YOLO_NAMES))
print(f"YOLO classes: {len(YOLO_NAMES)} | EfficientNet: {len(EFN_NAMES)}"
      f" | Shared (scored): {len(SHARED)}\n")

# ---- 5. CHECK API ----
print("Checking YOLO API...")
try:
    requests.get("http://localhost:8000/", timeout=5)
    print("YOLO API reachable.\n")
except Exception:
    print("\n*** ERROR: cannot reach YOLO API. Run: docker compose up (first tab) ***\n")
    raise SystemExit

# ---- 6. HELPERS ----
def efn_classify(cv_img, box):
    """Crop from a BGR OpenCV image and classify via the backend."""
    x1, y1, x2, y2 = box
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(cv_img.shape[1], x2); y2 = min(cv_img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return "unknown"
    crop = cv_img[y1:y2, x1:x2]
    res = efn.predict(crop)
    return res.get("predicted_class_name", "unknown")

def _flatten_box(box):
    if len(box) == 1 and isinstance(box[0], (list, tuple)):
        box = box[0]
    if len(box) == 2 and isinstance(box[0], (list, tuple)):
        box = [box[0][0], box[0][1], box[1][0], box[1][1]]
    return [int(float(box[0])), int(float(box[1])),
            int(float(box[2])), int(float(box[3]))]

def yolo_detect(img_path):
    with open(img_path, "rb") as f:
        r = requests.post(YOLO_API, files={"file": f})
    dets = []
    for d in r.json().get("objects", []):
        dets.append({"name": d.get("label_name", "unknown"),
                     "conf": float(d.get("confidence", 0)),
                     "box": _flatten_box(d.get("box", [0,0,0,0]))})
    return dets

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0

def read_gt(label_path, W, H):
    """Read labels. Handles BOTH box (5 nums) and polygon (class + many pts)."""
    gts = []
    if not os.path.exists(label_path):
        return gts
    for line in open(label_path):
        p = line.split()
        if len(p) < 5:
            continue
        cid = int(p[0])
        coords = list(map(float, p[1:]))
        if len(coords) == 4:
            # standard box: cx, cy, w, h
            cx, cy, w, h = coords
            x1 = (cx-w/2)*W; y1 = (cy-h/2)*H
            x2 = (cx+w/2)*W; y2 = (cy+h/2)*H
        else:
            # polygon: alternating x, y points -> take min/max as the box
            xs = coords[0::2]; ys = coords[1::2]
            x1 = min(xs)*W; y1 = min(ys)*H
            x2 = max(xs)*W; y2 = max(ys)*H
        gts.append((YOLO_NAMES[cid], [int(x1), int(y1), int(x2), int(y2)]))
    return gts

# ---- 7. EVALUATE ----
tp = {"YOLO": [], "EfficientNet": [], "Ensemble": []}
images = sorted(glob.glob(os.path.join(TEST_DIR, "images", "*")))
print(f"Found {len(images)} test images.\n")

for img_path in images:
    fn = os.path.splitext(os.path.basename(img_path))[0]
    lbl = os.path.join(TEST_DIR, "labels", fn + ".txt")
    cv_img = cv2.imread(img_path)          # BGR, as backend expects
    H, W = cv_img.shape[:2]
    gts = read_gt(lbl, W, H)
    dets = yolo_detect(img_path)
    print(f"  {os.path.basename(img_path)[:30]}: {len(gts)} true, {len(dets)} detected")

    for tname, gbox in gts:
        if tname not in SHARED:
            continue
        # B) EfficientNet only
        tp["EfficientNet"].append((tname, efn_classify(cv_img, gbox)))
        # match to YOLO
        best, bi = None, 0
        for d in dets:
            i = iou(gbox, d["box"])
            if i > bi: best, bi = d, i
        if best is None or bi < IOU_MATCH:
            tp["YOLO"].append((tname, "MISSED"))
            tp["Ensemble"].append((tname, "MISSED"))
        else:
            tp["YOLO"].append((tname, best["name"]))
            ens = best["name"] if best["conf"] >= CONF_THRESHOLD else efn_classify(cv_img, best["box"])
            tp["Ensemble"].append((tname, ens))

# ---- 8. METRICS ----
def metrics(pairs):
    total = len(pairs)
    correct = sum(1 for t, p in pairs if t == p)
    acc = correct/total if total else 0
    classes = set(t for t, _ in pairs) | set(p for _, p in pairs)
    P, R, F = [], [], []
    for c in classes:
        tpc = sum(1 for t, p in pairs if t == c and p == c)
        fpc = sum(1 for t, p in pairs if t != c and p == c)
        fnc = sum(1 for t, p in pairs if t == c and p != c)
        pr = tpc/(tpc+fpc) if (tpc+fpc) else 0
        rc = tpc/(tpc+fnc) if (tpc+fnc) else 0
        f1 = 2*pr*rc/(pr+rc) if (pr+rc) else 0
        if (tpc+fnc) > 0:
            P.append(pr); R.append(rc); F.append(f1)
    return acc, np.mean(P), np.mean(R), np.mean(F), total

print("\n" + "="*70)
print(f"{'Config':<18}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'N':>6}")
print("="*70)
rows = []
for cfg in ["YOLO", "EfficientNet", "Ensemble"]:
    acc, pr, rc, f1, n = metrics(tp[cfg])
    print(f"{cfg:<18}{acc:>10.3f}{pr:>11.3f}{rc:>9.3f}{f1:>8.3f}{n:>6}")
    rows.append([cfg, f"{acc:.3f}", f"{pr:.3f}", f"{rc:.3f}", f"{f1:.3f}", n])
print("="*70)

with open("comparison_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Config", "Accuracy", "Precision", "Recall", "F1", "N_objects"])
    w.writerows(rows)
print("\nSaved: comparison_results.csv")
print("\nDONE. Put comparison_results.csv into your Term 3 report.")
