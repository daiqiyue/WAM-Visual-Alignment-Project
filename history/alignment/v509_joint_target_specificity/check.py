"""Check whether archived joint visual relations identify the correct clean frame."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v506_paired_visual_readout.archive_readout import ARCHIVE, BASE, PLAN, loss, read, relation


HERE = Path(__file__).resolve().parent
LOCK = HERE/'plan_string_keys.json'
ALIGNED = BASE/'archived_clean_readout.json'
VIEWS = ('external','wrist')


def freeze():
    assert not LOCK.exists()
    original = read(PLAN)
    episodes = {}
    for row in original['samples']:
        spec = row['spec']
        assert spec['split']=='validation'
        episodes.setdefault(spec['episode_index'],[]).append(
            dict(window=row['index'],frame=spec['frame'],task=spec['task_index'],episode=spec['episode_index'])
        )
    assert len(episodes)==10 and all(len(rows)==2 for rows in episodes.values())
    groups = [sorted(rows,key=lambda row:row['frame']) for rows in episodes.values()]
    assert len({rows[0]['task'] for rows in groups})==10
    by_frame = {str(r['window']):r for rows in groups for r in rows}
    for rows in groups:
        assert rows[0]['task']==rows[1]['task'] and rows[1]['frame']-rows[0]['frame']>=100
    pairs = dict(within_episode=[tuple(r['window'] for r in rows) for rows in groups],
                 other_task_same_phase=[],other_task_other_phase=[])
    for a,b in combinations(groups,2):
        for phase in (0,1):
            pairs['other_task_same_phase'].append((a[phase]['window'],b[phase]['window']))
            pairs['other_task_other_phase'].append((a[phase]['window'],b[1-phase]['window']))
    aligned = read(ALIGNED)
    assert all(sha(path)==value for path,value in aligned['sources'].items())
    sources = {**aligned['sources'],str(Path(__file__)):sha(__file__),str(ALIGNED):sha(ALIGNED)}
    lock = dict(windows=by_frame,readers=original['readers'],pairs=pairs,sources=sources,
                contrast='Mean KL after swapping teachers between two clean windows minus mean KL at correct assignment. Each teacher and student appears once in both assignments. Same camera and reader.',
                scope='Released C0 frozen archive. Ten clean validation episodes with two normalized phases each. Different task implies different episode; no formal holdout or Plus access.')
    lock['identity_sha256'] = digest(lock)
    write(LOCK,lock)
    print('JOINT_TARGET_SPECIFICITY_LOCKED',lock['identity_sha256'],{k:len(v) for k,v in pairs.items()},flush=True)


def run():
    plan = read(LOCK)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in plan['sources'].items())
    report = read(ARCHIVE)
    assert sha(report['GPU_result'])==report['GPU_result_sha256']
    records = {r['index']:r for r in read(report['GPU_result'])['samples'] if r['split']=='validation'}
    windows = sorted(int(window) for window in plan['windows'])
    assert windows==sorted(records)
    ref = {(r['window'],r['reader'],r['view']):r['aligned'] for r in read(ALIGNED)['rows']}
    teacher, predicted = {}, {}
    for window in windows:
        row = records[window]
        assert row['episode_index']==plan['windows'][str(window)]['episode'] and row['actual_projection_replay_exact']
        assert sha(row['relation_file'])==row['relation_sha256']
        with np.load(row['relation_file'],allow_pickle=False) as archive:
            keys,values,target = [np.asarray(archive[k],dtype=np.float64) for k in ('k_repeat','v_repeat','teacher_repeat')]
        for i,view in enumerate(VIEWS):
            teacher[window,view] = relation(target[0,i],target[0,i])
            for reader in plan['readers']:
                predicted[window,view,reader] = relation(keys[reader,0,i],values[reader,0,i])
    observed = {(source,dest,view,reader):loss(predicted[source,view,reader],teacher[dest,view])
                for source in windows for dest in windows for view in VIEWS for reader in plan['readers']}
    assert all(abs(observed[w,w,v,r]-reference)<1e-9 for (w,r,v),reference in ref.items())
    summary,rows = {},[]
    for label,pairs in plan['pairs'].items():
        summary[label] = {}
        for view in VIEWS:
            deltas, distances = [],[]
            for a,b in pairs:
                ta,tb = teacher[a,view],teacher[b,view]
                distance = (loss(ta,tb)+loss(tb,ta))/2
                deltas_by_reader = {}
                for reader in plan['readers']:
                    correct = observed[a,a,view,reader]+observed[b,b,view,reader]
                    swapped = observed[a,b,view,reader]+observed[b,a,view,reader]
                    deltas_by_reader[reader] = (swapped-correct)/2
                delta = float(np.mean(list(deltas_by_reader.values())))
                deltas.append(delta)
                distances.append(distance)
                rows.append(dict(group=label,view=view,windows=[a,b],delta=delta,teacher_symmetric_kl=distance,
                                 delta_by_reader=deltas_by_reader))
            summary[label][view] = dict(pairs=len(deltas),correct_preferred=sum(x>0 for x in deltas),
                                        median_swap_penalty=float(np.median(deltas)),
                                        teacher_distance_median=float(np.median(distances)))
    output = HERE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),plan=plan['identity_sha256'],summary=summary,rows=rows,clean_windows=len(windows),
                      reproduced_aligned=len(ref),episodes=10,optimizer_updates=0,new_rollouts=0,plus_inputs=0))
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().mode]()
