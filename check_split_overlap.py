#!/usr/bin/env python3
from pathlib import Path
from collections import defaultdict
import hashlib
import re

ROOT = Path.home() / "Downloads" / "retrain"
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def image_files(split):
    folder = ROOT / split / "images"
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def original_stem(path):
    # Roboflow filenames usually look like: original_name.rf.<hash>.jpg
    name = path.name
    name = re.sub(r"\.rf\.[0-9a-fA-F]+(?=\.[^.]+$)", "", name)
    return Path(name).stem.lower()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

files = {split: image_files(split) for split in SPLITS}
stems = {
    split: defaultdict(list)
    for split in SPLITS
}
for split in SPLITS:
    for path in files[split]:
        stems[split][original_stem(path)].append(path.name)

print("DATASET SPLIT OVERLAP AUDIT")
print("=" * 72)
for split in SPLITS:
    print(f"{split:>5}: {len(files[split])} image files, "
          f"{len(stems[split])} normalized source names")

print("\nPOSSIBLE SOURCE-NAME OVERLAPS BETWEEN SPLITS")
print("=" * 72)
for i, a in enumerate(SPLITS):
    for b in SPLITS[i + 1:]:
        overlap = sorted(set(stems[a]) & set(stems[b]))
        print(f"\n{a} vs {b}: {len(overlap)} overlapping normalized names")
        for stem in overlap:
            print(f"  {stem}")
            for filename in stems[a][stem]:
                print(f"    {a}: {filename}")
            for filename in stems[b][stem]:
                print(f"    {b}: {filename}")

print("\nEXACT-BYTE DUPLICATES BETWEEN SPLITS")
print("=" * 72)
hashes = {split: defaultdict(list) for split in SPLITS}
for split in SPLITS:
    for path in files[split]:
        hashes[split][sha256(path)].append(path.name)

for i, a in enumerate(SPLITS):
    for b in SPLITS[i + 1:]:
        overlap = sorted(set(hashes[a]) & set(hashes[b]))
        print(f"\n{a} vs {b}: {len(overlap)} exact duplicate image hashes")
        for digest in overlap:
            print(f"  SHA256: {digest}")
            for filename in hashes[a][digest]:
                print(f"    {a}: {filename}")
            for filename in hashes[b][digest]:
                print(f"    {b}: {filename}")
