#!/usr/bin/env python3
import json
import shutil
from pathlib import Path

SRC = Path("term4_experiment_17class")
DST = Path("term4_yolo17")
SPLITS = ("train", "valid", "test")

if DST.exists():
    raise SystemExit(f"{DST} already exists. Nothing changed.")

for split in SPLITS:
    coco_path = SRC / split / "_annotations.coco.json"
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data["categories"]}
    images = {img["id"]: img for img in data["images"]}
    annotations = {image_id: [] for image_id in images}

    for ann in data["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)

    images_out = DST / split / "images"
    labels_out = DST / split / "labels"
    images_out.mkdir(parents=True, exist_ok=False)
    labels_out.mkdir(parents=True, exist_ok=False)

    polygon_count = 0
    skipped_segments = 0

    for image_id, image in images.items():
        filename = image["file_name"]
        width = float(image["width"])
        height = float(image["height"])
        shutil.copy2(SRC / split / filename, images_out / filename)

        lines = []
        for ann in annotations.get(image_id, []):
            class_id = int(ann["category_id"])
            segmentation = ann.get("segmentation", [])

            if not isinstance(segmentation, list):
                skipped_segments += 1
                continue

            for polygon in segmentation:
                if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                    skipped_segments += 1
                    continue

                points = []
                valid = True
                for i in range(0, len(polygon), 2):
                    x = min(1.0, max(0.0, float(polygon[i]) / width))
                    y = min(1.0, max(0.0, float(polygon[i + 1]) / height))
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        valid = False
                        break
                    points.extend([x, y])

                if valid:
                    coords = " ".join(f"{value:.6f}" for value in points)
                    lines.append(f"{class_id} {coords}")
                    polygon_count += 1
                else:
                    skipped_segments += 1

        label_path = labels_out / f"{Path(filename).stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    print(
        f"{split}: {len(images)} images, {polygon_count} YOLO polygons, "
        f"{skipped_segments} skipped segments"
    )

train_data = json.loads((SRC / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
names = [c["name"] for c in sorted(train_data["categories"], key=lambda c: c["id"])]
yaml_lines = [
    "path: .",
    "train: train/images",
    "val: valid/images",
    "test: test/images",
    f"nc: {len(names)}",
    "names:",
]
yaml_lines.extend(f"  {i}: {name}" for i, name in enumerate(names))
(DST / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
(DST / "README_TERM4_YOLO.txt").write_text(
    "YOLO segmentation export derived from term4_experiment_17class.\n"
    "The frozen term4_final_split and term4_experiment_17class datasets were not modified.\n",
    encoding="utf-8",
)

print(f"Created: {DST}")
print(f"Classes: {len(names)}")
print("Source datasets modified: NO")
