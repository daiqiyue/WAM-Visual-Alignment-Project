"""Register the second object's earlier observation in original clean demonstrations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
PLAN = HERE/'execution.json'
CONTACT = ALIGN/'v318_original_grasp_events'
RELEASE = WEEK/'release_verification/recovery_7559921'
BANK = WEEK/'scene_visual/bank_7557976'
LEAD = 32
SETTLE = 16


def pick(row, placed):
    by_target = defaultdict(list)
    for reading in row['labels']:
        by_target[reading['target']].append(reading)
    if len(by_target) != 2:
        return None, 'not_two_grasped_targets'
    ordered = sorted(by_target,key=lambda role:min(x['contact_step'] for x in by_target[role]))
    first, second = ordered
    first_step, next_step = (min(x['contact_step'] for x in by_target[role]) for role in ordered)
    if first_step == next_step:
        return None, 'simultaneous'
    usable = [r for r in by_target[second] if r['lead']==LEAD and r['contact_step']==next_step]
    if len(usable)!=1:
        return None, 'missing_registered_frame'
    frame, = usable
    releases = [e for e in placed if e['goal'][1]==first and first_step<=e['release']-1
                and frame['current']>=e['release']-1+SETTLE]
    if not releases:
        return None, 'unconfirmed_first_placement'
    release = min(releases,key=lambda e:e['release'])
    return dict(frame=frame['current'], second_contact=next_step, first_goal=release['goal'],
                first_release=release['release']-1, target=second, xyz=frame['world_point']), None


def freeze():
    assert not PLAN.exists()
    proof = read(CONTACT/'verified.json')
    sources = {Path(__file__),CONTACT/'plan.json',CONTACT/'verified.json',BANK/'verified.json',
               ALIGN.parent/'dataset_split_v3.json'}
    rows, exclusions = [], {}
    splits = defaultdict(set)
    for task in range(10):
        source, = CONTACT.glob(f'CPU_*_t{task}/completed.json')
        assert sha(source)==proof['sources'][str(source)]
        labeled = read(source)
        assert labeled['task']==task and labeled['original_clean_only'] and not labeled['new_rollouts']
        metadata = BANK/f'task_{task}'/'verified.json'
        library = metadata.with_name('library.npz')
        labels = metadata.with_name('validation_labels.json')
        registered = read(metadata)
        assert registered['bank']==sha(library) and registered['labels']==sha(labels)
        assert not set(registered['train_ids']) & set(registered['val_ids'])
        stage = RELEASE/f'task_{task}'/'records.json'
        sources.update((source,metadata,library,labels,stage))
        released = defaultdict(list)
        for r in read(stage)['events']:
            if r['label']=='placed':
                released[r['episode']].append(r)
        idx = {r['episode']:r for r in labeled['rows']}
        val_xyz = read(labels)
        with np.load(library,allow_pickle=False) as train:
            for split,subset in (('train',registered['train_ids']),('validation',registered['val_ids'])):
                for eid in subset:
                    assert idx[eid]['split']==split and eid not in splits[split]
                    splits[split].add(eid)
                    assert all(r['split']==split and r['raw_demo']==idx[eid]['raw_demo'] for r in released[eid])
                    chosen, omit = pick(idx[eid],released[eid])
                    if chosen is None:
                        tag = f'{task}/{split}/{omit}'
                        exclusions[tag] = exclusions.get(tag,0)+1
                        continue
                    j = registered['names'].index(chosen['target'])
                    zero = train[f'e{eid}_points'][j] if split=='train' else np.asarray(val_xyz[str(eid)])[j]
                    rows.append(dict(chosen, task=task, episode=eid, split=split, raw_demo=idx[eid]['raw_demo'],
                                     initial_xyz=zero.tolist()))
    assert len(splits['train'])==308 and len(splits['validation'])==70
    support = Counter((r['task'],r['target']) for r in rows if r['split']=='train')
    eligible = sorted({k for k,v in support.items() if v>=5})
    accepted = [r for r in rows if (r['task'],r['target']) in eligible]
    summary = {}
    for split in ('train','validation'):
        chosen = [r for r in accepted if r['split']==split]
        lengths = [float(100*np.linalg.norm(np.asarray(r['xyz'])[:2]-np.asarray(r['initial_xyz'])[:2])) for r in chosen]
        summary[split]=dict(qualified_before_group_filter=sum(r['split']==split for r in rows),
                            examples=len(chosen),tasks=len({r['task'] for r in chosen}),
                            xy_moved_over_1cm=sum(v>1 for v in lengths),
                            xy_moved_over_2cm=sum(v>2 for v in lengths),
                            median_movement_cm=float(np.median(lengths)) if lengths else None)
    write(PLAN,dict(sources={str(p):sha(p) for p in sorted(sources)},
                    lead_commands=LEAD,min_after_placed_commands=SETTLE,split_sizes={k:len(v) for k,v in splits.items()},
                    groups=eligible,registered=accepted,excluded=exclusions,summary=summary,
                    plus_training_inputs=0,plus_scores_read=0,new_rollouts=0))
    print(summary,flush=True)


if __name__=='__main__':
    freeze()
