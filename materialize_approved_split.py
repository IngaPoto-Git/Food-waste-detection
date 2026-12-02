#!/usr/bin/env python3
import csv, json, shutil
from collections import defaultdict
from pathlib import Path

SRC=Path('term4_source_audit')
PLAN=Path('term4_audit/APPROVED_group_aware_split_v3.csv')
DST=Path('term4_final_split')
SPLITS=('train','valid','test')
EXPECTED={'train':123,'valid':26,'test':26}

if DST.exists():
    raise SystemExit(f'{DST} already exists. Nothing changed. Rename/remove it only after review.')

# Read source COCO data and index images/annotations by unique source key.
source={}
category_by_name={}
for old_split in SPLITS:
    d=json.loads((SRC/old_split/'_annotations.coco.json').read_text(encoding='utf-8'))
    for c in d['categories']:
        category_by_name.setdefault(c['name'], {'name':c['name'], 'supercategory':c.get('supercategory','')})
    anns=defaultdict(list)
    for a in d['annotations']:
        anns[a['image_id']].append(a)
    for img in d['images']:
        key=f"{old_split}/{img['file_name']}"
        source[key]={'img':img,'anns':anns[img['id']], 'old_split':old_split}

rows=list(csv.DictReader(PLAN.open(encoding='utf-8')))
if len(rows)!=175: raise SystemExit(f'Expected 175 plan rows, found {len(rows)}')
if set(r['image_key'] for r in rows)!=set(source): raise SystemExit('Plan/source image keys differ. Nothing changed.')

for s in SPLITS: (DST/s).mkdir(parents=True, exist_ok=False)

# Use stable alphabetic category IDs in the new COCO files, retaining the project-level empty category.
cat_names=sorted(category_by_name)
cat_id={name:i for i,name in enumerate(cat_names)}
categories=[{'id':cat_id[n], 'name':n, 'supercategory':category_by_name[n]['supercategory']} for n in cat_names]

counts=defaultdict(int)
group_splits=defaultdict(set)
for split in SPLITS:
    out_images=[]; out_anns=[]; next_img=1; next_ann=1
    for r in [x for x in rows if x['proposed_split']==split]:
        rec=source[r['image_key']]; old=rec['old_split']; fn=r['filename']
        src_file=SRC/old/fn; dst_file=DST/split/fn
        if not src_file.exists(): raise SystemExit(f'Missing source image: {src_file}')
        shutil.copy2(src_file,dst_file)
        new_img=dict(rec['img']); old_img_id=new_img['id']; new_img['id']=next_img
        out_images.append(new_img)
        # map original category ID -> name from that split file
        split_data=json.loads((SRC/old/'_annotations.coco.json').read_text(encoding='utf-8'))
        old_cat={c['id']:c['name'] for c in split_data['categories']}
        for a in rec['anns']:
            na=dict(a); na['id']=next_ann; na['image_id']=next_img; na['category_id']=cat_id[old_cat[a['category_id']]]
            out_anns.append(na); next_ann+=1
        next_img+=1; counts[split]+=1
        if r['related_group']: group_splits[r['related_group']].add(split)
    coco={'images':out_images,'annotations':out_anns,'categories':categories}
    (DST/split/'_annotations.coco.json').write_text(json.dumps(coco),encoding='utf-8')

bad={g:ss for g,ss in group_splits.items() if len(ss)>1}
if dict(counts)!=EXPECTED or bad:
    raise SystemExit(f'Post-check failed counts={dict(counts)} bad_groups={bad}')

(DST/'README_TERM4_SPLIT.txt').write_text(
    'Term 4 local materialized split from APPROVED_group_aware_split_v3.csv\n'
    'Train=123, Valid=26, Test=26. Confirmed related-image groups remain indivisible.\n'
    'Source audit dataset remains untouched in term4_source_audit/.\n',encoding='utf-8')
print('Created:',DST)
print('Counts:',dict(counts))
print('Related groups crossing splits:',len(bad))
print('Source dataset modified: NO')
