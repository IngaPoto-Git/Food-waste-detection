#!/usr/bin/env python3
import csv, json, random
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path('term4_source_audit'); AUDIT=Path('term4_audit')
TARGET={'train':123,'valid':26,'test':26}; SPLITS=('train','valid','test')
CONFIRMED=set(range(1,13))|{15}; SEED=3936071; ITERATIONS=50000
BOTH={'rice','black bean','pasta','chicken','vegetables','tomato','bread','mushrooms','baked potatoes'}
YOLO={'plate','garbage','fork','knife','spoon','board','cup','bowl'}
PRIORITY=BOTH|YOLO
records={}; all_classes=set()
for split in SPLITS:
    d=json.loads((ROOT/split/'_annotations.coco.json').read_text())
    cats={c['id']:c['name'] for c in d['categories']}
    all_classes|={n for n in cats.values() if n!='food-waste-detection'}
    names={i['id']:i['file_name'] for i in d['images']}; by=defaultdict(set)
    for a in d['annotations']:
        n=cats[a['category_id']]
        if n!='food-waste-detection': by[a['image_id']].add(n)
    for iid,fn in names.items(): records[f'{split}/{fn}']={'filename':fn,'old_split':split,'labels':by[iid]}
if len(records)!=175: raise SystemExit(f'Expected 175 images, found {len(records)}')
parent={k:k for k in records}
def find(x):
    while parent[x]!=x:
        parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[rb]=ra
for r in csv.DictReader((AUDIT/'visual_similarity_candidates.csv').open()):
    if int(r['rank']) in CONFIRMED: union(f"{r['split_a']}/{r['image_a']}",f"{r['split_b']}/{r['image_b']}")
um=defaultdict(list)
for k in records: um[find(k)].append(k)
units=[]
for m in um.values():
    labs=set()
    for k in m: labs|=records[k]['labels']
    units.append({'members':sorted(m),'size':len(m),'labels':labs})
totals=Counter()
for r in records.values(): totals.update(r['labels'])
rng=random.Random(SEED); best=None
for _ in range(ITERATIONS):
    order=units[:]; rng.shuffle(order)
    assigned={'test':[],'valid':[],'train':[]}; rem={'test':26,'valid':26}
    # Randomly fill test and validation exactly; singleton units make exact fill feasible.
    for split in ('test','valid'):
        candidates=order[:]; rng.shuffle(candidates)
        chosen=[]; left=rem[split]
        # Prefer units containing priority classes currently absent.
        covered=set()
        candidates.sort(key=lambda u:(-len((u['labels']&PRIORITY)-covered), rng.random()))
        for u in candidates:
            if u not in order or u['size']>left: continue
            if left==0: break
            chosen.append(u); order.remove(u); left-=u['size']; covered|=u['labels']
        if left:
            break
        assigned[split]=chosen
    else:
        assigned['train']=order
        if sum(u['size'] for u in order)!=123: continue
        cov={s:Counter() for s in SPLITS}
        for s in SPLITS:
            for u in assigned[s]:
                for c in u['labels']: cov[s][c]+=u['size']
        score=0.0
        for c in PRIORITY:
            for s,ratio in [('train',.70),('valid',.15),('test',.15)]:
                desired=totals[c]*ratio
                score+=abs(cov[s][c]-desired)/(max(1,totals[c])**0.5)
            if cov['valid'][c]==0: score+=1000
            if cov['test'][c]==0: score+=1500
            if cov['train'][c]==0: score+=3000
        if best is None or score<best[0]: best=(score,assigned,cov)
if best is None: raise SystemExit('Could not find exact 123/26/26 proposal')
score,assigned,cov=best
rows=[]; gid=0
for s in SPLITS:
    for u in assigned[s]:
        group=''
        if u['size']>1: gid+=1; group=f'RG{gid:02d}'
        for k in u['members']:
            r=records[k]; rows.append({'image_key':k,'filename':r['filename'],'old_split':r['old_split'],'proposed_split':s,'related_group':group,'class_count':len(r['labels']),'classes':';'.join(sorted(r['labels']))})
rows.sort(key=lambda r:(SPLITS.index(r['proposed_split']),r['related_group'],r['filename']))
with (AUDIT/'proposed_group_aware_split_v2.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
coverage=[]
for c in sorted(all_classes): coverage.append({'class':c,'priority_role':'both_models' if c in BOTH else 'yolo_only' if c in YOLO else 'other','total_source_images':totals[c],'train_images':cov['train'][c],'valid_images':cov['valid'][c],'test_images':cov['test'][c]})
with (AUDIT/'proposed_split_class_coverage_v2.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=coverage[0]); w.writeheader(); w.writerows(coverage)
miss={s:[c for c in sorted(PRIORITY) if cov[s][c]==0] for s in SPLITS}
with (AUDIT/'proposed_split_summary_v2.txt').open('w') as f:
    f.write('TERM 4 GROUP-AWARE SPLIT PROPOSAL V2\n\ntrain: 123 images\nvalid: 26 images\ntest: 26 images\n\nPriority class coverage:\n')
    for c in sorted(PRIORITY): f.write(f"  {c}: train={cov['train'][c]}, valid={cov['valid'][c]}, test={cov['test'][c]}\n")
    for s in SPLITS: f.write(f"\nPriority classes missing from {s}: {', '.join(miss[s]) if miss[s] else 'None'}\n")
    f.write('\nProposal only; no images or annotations were moved or modified.\n')
print('Images: 175')
print('Indivisible units:',len(units))
print('Proposed counts: train=123, valid=26, test=26')
for s in SPLITS: print(f'Priority classes missing from {s}:',miss[s] or 'None')
print('Saved: term4_audit/proposed_group_aware_split_v2.csv')
print('Saved: term4_audit/proposed_split_class_coverage_v2.csv')
print('Saved: term4_audit/proposed_split_summary_v2.txt')
