#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import yaml

ROOT=Path('term4_yolo17')
with open(ROOT/'data.yaml','r',encoding='utf-8') as f:
    cfg=yaml.safe_load(f)
names=cfg['names']
if isinstance(names,dict): names=[names[i] for i in range(len(names))]
NC=len(names)
print(f'Configured classes: {NC}')
all_ok=True
for split in ['train','valid','test']:
    images=sorted(p for p in (ROOT/split/'images').iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    labels=sorted((ROOT/split/'labels').glob('*.txt'))
    image_stems={p.stem for p in images}; label_stems={p.stem for p in labels}
    missing_labels=image_stems-label_stems; orphan_labels=label_stems-image_stems
    counts=Counter(); bad=[]; polygons=0
    for lf in labels:
        for lineno,line in enumerate(lf.read_text(encoding='utf-8').splitlines(),1):
            if not line.strip(): continue
            parts=line.split()
            try:
                cid=int(parts[0]); coords=[float(x) for x in parts[1:]]
            except Exception:
                bad.append((lf.name,lineno,'parse error')); continue
            if cid<0 or cid>=NC: bad.append((lf.name,lineno,f'class id {cid} out of range')); continue
            if len(coords)<6 or len(coords)%2: bad.append((lf.name,lineno,f'invalid coordinate count {len(coords)}')); continue
            if any(x<0 or x>1 for x in coords): bad.append((lf.name,lineno,'coordinate outside [0,1]')); continue
            counts[cid]+=1; polygons+=1
    ok=not missing_labels and not orphan_labels and not bad
    all_ok &= ok
    print('\n'+split.upper())
    print(f'  images: {len(images)}')
    print(f'  labels: {len(labels)}')
    print(f'  polygons: {polygons}')
    print(f'  missing label files: {len(missing_labels)}')
    print(f'  orphan label files: {len(orphan_labels)}')
    print(f'  malformed label lines: {len(bad)}')
    print('  class polygons:')
    for i,n in enumerate(names): print(f'    {i:>2} {n:<20} {counts[i]}')
    if bad:
        print('  first errors:')
        for x in bad[:10]: print('   ',x)
print('\nFINAL:', 'PASS' if all_ok else 'FAIL')
