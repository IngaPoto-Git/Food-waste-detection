#!/usr/bin/env python3
import csv, json, random, math
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('term4_source_audit')
AUDIT=Path('term4_audit')
V2=AUDIT/'proposed_group_aware_split_v2.csv'
OUT=AUDIT/'proposed_group_aware_split_v3.csv'
COVER=AUDIT/'proposed_split_class_coverage_v3.csv'
SUMMARY=AUDIT/'proposed_split_summary_v3.txt'
SPLITS=('train','valid','test')
TARGET={'train':123,'valid':26,'test':26}
SEED=3936071
STEPS=250000

BOTH={'rice','black bean','pasta','chicken','vegetables','tomato','bread','mushrooms','baked potatoes'}
YOLO={'plate','garbage','fork','knife','spoon','board','cup','bowl'}
PRIORITY=BOTH|YOLO

# Read image-level class labels from clean COCO export.
labels={}; all_classes=set()
for split in SPLITS:
    d=json.loads((ROOT/split/'_annotations.coco.json').read_text(encoding='utf-8'))
    cats={c['id']:c['name'] for c in d['categories']}
    all_classes|={n for n in cats.values() if n!='food-waste-detection'}
    names={i['id']:i['file_name'] for i in d['images']}
    by=defaultdict(set)
    for a in d['annotations']:
        n=cats[a['category_id']]
        if n!='food-waste-detection': by[a['image_id']].add(n)
    for iid,fn in names.items(): labels[f'{split}/{fn}']=by[iid]

# Recreate indivisible units from V2: confirmed groups stay together; blank group rows are singletons.
rows=list(csv.DictReader(V2.open(encoding='utf-8')))
unit_rows=defaultdict(list)
for i,r in enumerate(rows):
    uid=r['related_group'] or f'SINGLE_{i:04d}'
    unit_rows[uid].append(r)
units={}
for uid,rs in unit_rows.items():
    labs=set()
    for r in rs: labs|=labels[r['image_key']]
    units[uid]={'rows':rs,'size':len(rs),'labels':labs,'split':rs[0]['proposed_split']}

if sum(u['size'] for u in units.values())!=175:
    raise SystemExit('Unit reconstruction did not produce 175 images')

class_totals=Counter()
for labs in labels.values(): class_totals.update(labs)

def coverage(state):
    cov={s:Counter() for s in SPLITS}
    for uid,s in state.items():
        u=units[uid]
        for c in u['labels']: cov[s][c]+=u['size']
    return cov

def required_train(c):
    t=class_totals[c]
    if c in BOTH:
        return max(1, min(3, t-2))  # leaves room for at least one valid and one test image
    return 1

def score(state):
    cov=coverage(state)
    value=0.0
    # Hard coverage constraints for retained classes.
    for c in PRIORITY:
        tr,va,te=cov['train'][c],cov['valid'][c],cov['test'][c]
        if tr<required_train(c): value += 100000*(required_train(c)-tr)
        if va<1: value += 100000
        if te<1: value += 100000
        # Soft ratio and stronger training representation for both-model food classes.
        target=(class_totals[c]*.70,class_totals[c]*.15,class_totals[c]*.15)
        w=8.0 if c in BOTH else 2.0
        value += w*(abs(tr-target[0])+abs(va-target[1])+abs(te-target[2]))/max(1,math.sqrt(class_totals[c]))
    return value,cov

state={uid:u['split'] for uid,u in units.items()}
counts=Counter()
for uid,s in state.items(): counts[s]+=units[uid]['size']
if dict(counts)!=TARGET:
    raise SystemExit(f'V2 counts are not exact: {dict(counts)}')

rng=random.Random(SEED)
current_score,current_cov=score(state)
best_state=state.copy(); best_score=current_score; best_cov=current_cov
by_size=defaultdict(list)
for uid,u in units.items(): by_size[u['size']].append(uid)

# Same-size cross-split swaps preserve 123/26/26 exactly and keep all confirmed groups intact.
for step in range(STEPS):
    size=rng.choice(list(by_size))
    pool=by_size[size]
    a,b=rng.sample(pool,2)
    if state[a]==state[b]: continue
    old_a,old_b=state[a],state[b]
    state[a],state[b]=old_b,old_a
    new_score,new_cov=score(state)
    temp=max(0.02, 5.0*(1-step/STEPS))
    accept=new_score<=current_score or rng.random()<math.exp((current_score-new_score)/temp)
    if accept:
        current_score,current_cov=new_score,new_cov
        if new_score<best_score:
            best_score=new_score; best_state=state.copy(); best_cov=new_cov
    else:
        state[a],state[b]=old_a,old_b

state=best_state; cov=best_cov
missing={s:[c for c in sorted(PRIORITY) if cov[s][c]==0] for s in SPLITS}
weak_train=[c for c in sorted(BOTH) if cov['train'][c]<required_train(c)]

# Write V3 proposal.
out_rows=[]
for uid,u in units.items():
    new_split=state[uid]
    for r in u['rows']:
        x=dict(r); x['proposed_split']=new_split; out_rows.append(x)
out_rows.sort(key=lambda r:(SPLITS.index(r['proposed_split']),r['related_group'],r['filename']))
with OUT.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=out_rows[0].keys()); w.writeheader(); w.writerows(out_rows)

coverage_rows=[]
for c in sorted(all_classes):
    coverage_rows.append({'class':c,'priority_role':'both_models' if c in BOTH else 'yolo_only' if c in YOLO else 'other','total_source_images':class_totals[c],'train_images':cov['train'][c],'valid_images':cov['valid'][c],'test_images':cov['test'][c]})
with COVER.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=coverage_rows[0].keys()); w.writeheader(); w.writerows(coverage_rows)

with SUMMARY.open('w',encoding='utf-8') as f:
    f.write('TERM 4 GROUP-AWARE SPLIT PROPOSAL V3\n\n')
    f.write('train: 123 images\nvalid: 26 images\ntest: 26 images\n\n')
    f.write('Priority class coverage:\n')
    for c in sorted(PRIORITY): f.write(f"  {c}: train={cov['train'][c]}, valid={cov['valid'][c]}, test={cov['test'][c]}\n")
    for s in SPLITS: f.write(f"\nPriority classes missing from {s}: {', '.join(missing[s]) if missing[s] else 'None'}\n")
    f.write(f"Both-model classes below minimum training representation: {', '.join(weak_train) if weak_train else 'None'}\n")
    f.write('\nProposal only; no images or annotations were moved or modified.\n')

print('Images: 175')
print('Proposed counts: train=123, valid=26, test=26')
for s in SPLITS: print(f'Priority classes missing from {s}:',missing[s] or 'None')
print('Both-model classes below minimum training representation:',weak_train or 'None')
print('black bean coverage:',f"train={cov['train']['black bean']}, valid={cov['valid']['black bean']}, test={cov['test']['black bean']}")
print('Saved:',OUT)
print('Saved:',COVER)
print('Saved:',SUMMARY)
