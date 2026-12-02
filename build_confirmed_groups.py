#!/usr/bin/env python3
import csv
from pathlib import Path
from collections import defaultdict

REPORT = Path("term4_audit/visual_similarity_candidates.csv")
OUT = Path("term4_audit/confirmed_related_groups.txt")
CONFIRMED_RANKS = set(range(1, 13)) | {15}

rows = list(csv.DictReader(REPORT.open(encoding="utf-8")))
confirmed = [r for r in rows if int(r["rank"]) in CONFIRMED_RANKS]

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for r in confirmed:
    a = f'{r["split_a"]}/{r["image_a"]}'
    b = f'{r["split_b"]}/{r["image_b"]}'
    union(a, b)

for r in confirmed:
    find(f'{r["split_a"]}/{r["image_a"]}')
    find(f'{r["split_b"]}/{r["image_b"]}')

groups = defaultdict(list)
for item in parent:
    groups[find(item)].append(item)

sorted_groups = sorted((sorted(v) for v in groups.values()), key=lambda g: (-len(g), g[0]))

with OUT.open("w", encoding="utf-8") as f:
    f.write("CONFIRMED RELATED-IMAGE GROUPS\n\n")
    f.write("Based on manual review: pairs 1-12 and 15 are confirmed related.\n")
    f.write("Pairs 13, 14, 16, 17 are different; pair 18 is uncertain and excluded.\n\n")
    for i, group in enumerate(sorted_groups, 1):
        splits = sorted({item.split('/',1)[0] for item in group})
        f.write(f"Group {i} ({len(group)} images; current splits: {', '.join(splits)})\n")
        for item in group:
            f.write(f"  {item}\n")
        f.write("\n")

print(f"Confirmed manual pairs: {len(confirmed)}")
print(f"Connected related-image groups: {len(sorted_groups)}")
print(f"Images in confirmed groups: {sum(len(g) for g in sorted_groups)}")
print(f"Saved: {OUT}")
