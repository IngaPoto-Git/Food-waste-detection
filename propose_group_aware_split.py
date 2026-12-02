#!/usr/bin/env python3
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("term4_source_audit")
AUDIT = Path("term4_audit")
CANDIDATES = AUDIT / "visual_similarity_candidates.csv"
OUT_PLAN = AUDIT / "proposed_group_aware_split.csv"
OUT_COVERAGE = AUDIT / "proposed_split_class_coverage.csv"
OUT_SUMMARY = AUDIT / "proposed_split_summary.txt"

SPLITS = ("train", "valid", "test")
TARGET_COUNTS = {"train": 123, "valid": 26, "test": 26}
TARGET_RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}
CONFIRMED_RANKS = set(range(1, 13)) | {15}
SEED = 3936071
ITERATIONS = 5000

# Priority classes selected for the Term 4 comparison.
BOTH_MODELS = {
    "rice", "black bean", "pasta", "chicken", "vegetables",
    "tomato", "bread", "mushrooms", "baked potatoes"
}
YOLO_ONLY = {"plate", "garbage", "fork", "knife", "spoon", "board", "cup", "bowl"}
PRIORITY = BOTH_MODELS | YOLO_ONLY

# ---------- Read COCO annotations and build image-level class sets ----------
records = {}
all_class_names = set()
for old_split in SPLITS:
    ann_path = ROOT / old_split / "_annotations.coco.json"
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    all_class_names.update(name for name in categories.values() if name != "food-waste-detection")
    image_names = {img["id"]: img["file_name"] for img in data.get("images", [])}
    labels_by_image = defaultdict(set)
    for ann in data.get("annotations", []):
        name = categories.get(ann["category_id"])
        if name and name != "food-waste-detection":
            labels_by_image[ann["image_id"]].add(name)
    for image_id, filename in image_names.items():
        key = f"{old_split}/{filename}"
        records[key] = {
            "old_split": old_split,
            "filename": filename,
            "labels": labels_by_image.get(image_id, set()),
        }

if len(records) != 175:
    raise SystemExit(f"Expected 175 images but found {len(records)} in COCO files")

# ---------- Union-find for the manually confirmed related-image pairs ----------
parent = {key: key for key in records}

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    if a not in parent or b not in parent:
        raise KeyError(f"Confirmed-pair image not found in COCO export: {a if a not in parent else b}")
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

with CANDIDATES.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if int(row["rank"]) in CONFIRMED_RANKS:
            union(f'{row["split_a"]}/{row["image_a"]}', f'{row["split_b"]}/{row["image_b"]}')

units_map = defaultdict(list)
for key in records:
    units_map[find(key)].append(key)

units = []
for members in units_map.values():
    labels = set()
    for key in members:
        labels.update(records[key]["labels"])
    units.append({"members": sorted(members), "size": len(members), "labels": labels})

# ---------- Class totals at image-presence level ----------
class_totals = Counter()
for rec in records.values():
    class_totals.update(rec["labels"])

# Prioritise rare retained classes more heavily.
def class_weight(name):
    base = 10.0 if name in BOTH_MODELS else 4.0 if name in YOLO_ONLY else 0.5
    return base / max(1.0, class_totals[name] ** 0.5)

rng = random.Random(SEED)
best = None

for iteration in range(ITERATIONS):
    order = units[:]
    rng.shuffle(order)
    # Place large/rare units early while still varying order.
    order.sort(key=lambda u: (
        -sum(class_weight(c) for c in u["labels"]),
        -u["size"],
        rng.random()
    ))

    assigned = {s: [] for s in SPLITS}
    sizes = Counter()
    coverage = {s: Counter() for s in SPLITS}

    for unit in order:
        choices = []
        for split in SPLITS:
            new_size = sizes[split] + unit["size"]
            over = max(0, new_size - TARGET_COUNTS[split])
            size_cost = abs(new_size - TARGET_COUNTS[split]) * 1.0 + over * 8.0

            class_cost = 0.0
            for cls in unit["labels"]:
                desired = class_totals[cls] * TARGET_RATIOS[split]
                before = abs(coverage[split][cls] - desired)
                after = abs((coverage[split][cls] + unit["size"]) - desired)
                class_cost += (after - before) * class_weight(cls)

            # Encourage priority classes to appear in validation/test.
            missing_bonus = 0.0
            if split in {"valid", "test"}:
                for cls in unit["labels"] & PRIORITY:
                    if coverage[split][cls] == 0:
                        missing_bonus -= 3.0 * class_weight(cls)

            choices.append((size_cost + class_cost + missing_bonus + rng.random() * 0.01, split))

        _, chosen = min(choices)
        assigned[chosen].append(unit)
        sizes[chosen] += unit["size"]
        for cls in unit["labels"]:
            coverage[chosen][cls] += unit["size"]

    # Global score.
    score = sum((sizes[s] - TARGET_COUNTS[s]) ** 2 * 10 for s in SPLITS)
    for cls in PRIORITY:
        # Missing retained classes are heavily penalised where representation makes it feasible.
        if class_totals[cls] >= 3:
            if coverage["valid"][cls] == 0:
                score += 500
            if coverage["test"][cls] == 0:
                score += 700
        for split in SPLITS:
            desired = class_totals[cls] * TARGET_RATIOS[split]
            score += abs(coverage[split][cls] - desired) * class_weight(cls) * 5

    if best is None or score < best[0]:
        best = (score, assigned, sizes, coverage)

score, assigned, sizes, coverage = best

# ---------- Write proposal ----------
rows = []
group_id = 0
for split in SPLITS:
    for unit in assigned[split]:
        if len(unit["members"]) > 1:
            group_id += 1
            gid = f"RG{group_id:02d}"
        else:
            gid = ""
        for key in unit["members"]:
            rec = records[key]
            rows.append({
                "image_key": key,
                "filename": rec["filename"],
                "old_split": rec["old_split"],
                "proposed_split": split,
                "related_group": gid,
                "class_count": len(rec["labels"]),
                "classes": ";".join(sorted(rec["labels"])),
            })

rows.sort(key=lambda r: (SPLITS.index(r["proposed_split"]), r["related_group"], r["filename"]))
with OUT_PLAN.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

coverage_rows = []
for cls in sorted(all_class_names):
    coverage_rows.append({
        "class": cls,
        "priority_role": "both_models" if cls in BOTH_MODELS else "yolo_only" if cls in YOLO_ONLY else "other",
        "total_source_images": class_totals[cls],
        "train_images": coverage["train"][cls],
        "valid_images": coverage["valid"][cls],
        "test_images": coverage["test"][cls],
    })
with OUT_COVERAGE.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=coverage_rows[0].keys())
    writer.writeheader()
    writer.writerows(coverage_rows)

missing_valid = [c for c in sorted(PRIORITY) if coverage["valid"][c] == 0]
missing_test = [c for c in sorted(PRIORITY) if coverage["test"][c] == 0]

with OUT_SUMMARY.open("w", encoding="utf-8") as f:
    f.write("TERM 4 GROUP-AWARE SPLIT PROPOSAL\n\n")
    f.write(f"Optimisation seed: {SEED}\n")
    f.write(f"Iterations: {ITERATIONS}\n")
    f.write(f"Units: {len(units)} (10 confirmed multi-image groups plus singletons)\n")
    f.write(f"Images: {len(records)}\n\n")
    for split in SPLITS:
        f.write(f"{split}: {sizes[split]} images\n")
    f.write("\nPriority class coverage:\n")
    for cls in sorted(PRIORITY):
        f.write(f"  {cls}: train={coverage['train'][cls]}, valid={coverage['valid'][cls]}, test={coverage['test'][cls]}\n")
    f.write("\nPriority classes missing from validation: " + (", ".join(missing_valid) if missing_valid else "None") + "\n")
    f.write("Priority classes missing from test: " + (", ".join(missing_test) if missing_test else "None") + "\n")
    f.write("\nThis is a proposal only. No source image or annotation file was moved or modified.\n")

print(f"Images: {len(records)}")
print(f"Indivisible units: {len(units)}")
print(f"Proposed counts: train={sizes['train']}, valid={sizes['valid']}, test={sizes['test']}")
print("Priority classes missing from validation:", missing_valid or "None")
print("Priority classes missing from test:", missing_test or "None")
print(f"Saved: {OUT_PLAN}")
print(f"Saved: {OUT_COVERAGE}")
print(f"Saved: {OUT_SUMMARY}")
