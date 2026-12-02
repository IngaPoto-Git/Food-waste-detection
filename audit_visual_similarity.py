#!/usr/bin/env python3
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import csv
import itertools

ROOT = Path("term4_source_audit")
OUT_DIR = Path("term4_audit")
REPORT = OUT_DIR / "visual_similarity_candidates.csv"
THUMB = 64
TOP_N = 40
EXTS = {".jpg", ".jpeg", ".png"}


def load_feature(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Letterbox rather than stretch so portrait/landscape structure is preserved.
        canvas = Image.new("RGB", (THUMB, THUMB), (0, 0, 0))
        copy = im.copy()
        copy.thumbnail((THUMB, THUMB), Image.LANCZOS)
        x = (THUMB - copy.width) // 2
        y = (THUMB - copy.height) // 2
        canvas.paste(copy, (x, y))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        # Combine coarse RGB appearance and luminance structure.
        gray = np.asarray(canvas.convert("L"), dtype=np.float32) / 255.0
        rgb_small = np.asarray(canvas.resize((16, 16), Image.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
        gray_small = np.asarray(canvas.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
        feature = np.concatenate([rgb_small, gray_small])
        feature -= feature.mean()
        norm = np.linalg.norm(feature)
        if norm > 0:
            feature /= norm
        return feature


def split_of(path):
    return path.parent.name

images = []
for split in ("train", "valid", "test"):
    folder = ROOT / split
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTS:
            images.append(path)

if len(images) != 175:
    print(f"Warning: expected 175 images, found {len(images)}")

features = {path: load_feature(path) for path in images}
pairs = []

for a, b in itertools.combinations(images, 2):
    # Cross-split pairs are the priority for leakage review.
    if split_of(a) == split_of(b):
        continue
    similarity = float(np.dot(features[a], features[b]))
    pairs.append((similarity, a, b))

pairs.sort(key=lambda x: x[0], reverse=True)
selected = pairs[:TOP_N]
OUT_DIR.mkdir(parents=True, exist_ok=True)

with REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["rank", "similarity", "split_a", "image_a", "split_b", "image_b"])
    for rank, (score, a, b) in enumerate(selected, 1):
        writer.writerow([rank, f"{score:.6f}", split_of(a), a.name, split_of(b), b.name])

print(f"Images analysed: {len(images)}")
print(f"Cross-split pairs compared: {len(pairs)}")
print(f"Top candidate pairs saved: {len(selected)}")
print(f"Report: {REPORT}")
print("\nTop 10 candidates:")
for rank, (score, a, b) in enumerate(selected[:10], 1):
    print(f"{rank:>2}. {score:.4f} | {split_of(a)}/{a.name} | {split_of(b)}/{b.name}")
