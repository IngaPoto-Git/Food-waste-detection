#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import yaml

root = Path.home() / "Downloads" / "retrain"

with open(root / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]
if isinstance(names, dict):
    names = [names[i] for i in range(len(names))]

print(f"Configured classes: {len(names)}")

for split in ["train", "valid", "test"]:
    images_dir = root / split / "images"
    labels_dir = root / split / "labels"

    image_files = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    label_files = list(labels_dir.glob("*.txt"))

    instance_counts = Counter()
    image_counts = Counter()
    invalid_lines = 0
    unknown_ids = Counter()

    for label_file in label_files:
        classes_in_image = set()
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    class_id = int(float(parts[0]))
                except ValueError:
                    invalid_lines += 1
                    continue

                if class_id < 0 or class_id >= len(names):
                    unknown_ids[class_id] += 1
                    continue

                instance_counts[class_id] += 1
                classes_in_image.add(class_id)

        for class_id in classes_in_image:
            image_counts[class_id] += 1

    print("\n" + "=" * 82)
    print(
        f"{split.upper()}: {len(image_files)} images | "
        f"{len(label_files)} label files | "
        f"{sum(instance_counts.values())} object instances"
    )
    print("=" * 82)
    print(f"{'ID':>3}  {'Class':<32} {'Instances':>10} {'Images':>8}")

    for class_id, class_name in enumerate(names):
        print(
            f"{class_id:>3}  {class_name:<32} "
            f"{instance_counts[class_id]:>10} {image_counts[class_id]:>8}"
        )

    missing_classes = [
        names[i] for i in range(len(names))
        if instance_counts[i] == 0
    ]

    low_classes = [
        (names[i], instance_counts[i], image_counts[i])
        for i in range(len(names))
        if 0 < instance_counts[i] < 10
    ]

    print(f"\nClasses with zero {split} instances: {len(missing_classes)}")
    if missing_classes:
        print(", ".join(missing_classes))

    print(f"Classes with fewer than 10 {split} instances: {len(low_classes)}")
    for name, instances, images in low_classes:
        print(f"  {name}: {instances} instances in {images} images")

    if invalid_lines:
        print(f"Invalid label lines: {invalid_lines}")
    if unknown_ids:
        print("Unknown class IDs:", dict(unknown_ids))
