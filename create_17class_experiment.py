#!/usr/bin/env python3
import json, shutil
from pathlib import Path
SRC=Path('term4_final_split'); DST=Path('term4_experiment_17class')
SPLITS=('train','valid','test')
KEEP=['baked potatoes','black bean','board','bowl','bread','chicken','cup','fork','garbage','knife','mushrooms','pasta','plate','rice','spoon','tomato','vegetables']
if DST.exists(): raise SystemExit(f'{DST} already exists. Nothing changed.')
for split in SPLITS:
    d=json.loads((SRC/split/'_annotations.coco.json').read_text())
    oldcat={c['id']:c['name'] for c in d['categories']}
    new_id={n:i for i,n in enumerate(KEEP)}
    cats=[{'id':i,'name':n,'supercategory':'food-waste-detection'} for n,i in new_id.items()]
    kept=[]
    for a in d['annotations']:
        n=oldcat[a['category_id']]
        if n in new_id:
            x=dict(a); x['category_id']=new_id[n]; kept.append(x)
    out=DST/split; out.mkdir(parents=True)
    for img in d['images']:
        shutil.copy2(SRC/split/img['file_name'], out/img['file_name'])
    coco={'images':d['images'],'annotations':kept,'categories':cats}
    (out/'_annotations.coco.json').write_text(json.dumps(coco))
    print(f'{split}: {len(d["images"])} images, {len(kept)} retained annotations')
(DST/'README_TERM4_EXPERIMENT.txt').write_text('17-class Term 4 experimental copy derived from frozen term4_final_split. Source split is unchanged.\n')
print('Created:',DST)
print('Classes:',len(KEEP))
print('Source baseline modified: NO')
