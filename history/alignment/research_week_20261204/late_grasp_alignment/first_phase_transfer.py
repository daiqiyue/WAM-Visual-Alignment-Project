"""Test the later-stage shared readout before the first grasp on untouched clean episodes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import fit as previous
from . import shared_readout as shared
from .plan import HERE, WEEK, read, sha, write


SOURCE=WEEK/'temporal_target/registered_7576001/verified.json'
LOCK=HERE/'first_phase_transfer_execution.json'
MODEL=HERE/'shared_GPU_7595799'


def freeze():
    assert not LOCK.exists()
    archive=read(SOURCE)
    result=read(MODEL/'verified.json')
    assert result['lock']==sha(shared.LOCK) and result['models_sha256']==sha(MODEL/'models.json')
    assert result['frames_sha256']==sha(MODEL/'frame_hashes.json')
    assert result['plus_training_inputs']==result['new_policy_rollouts']==0 and archive['validation']==70
    inputs=read(previous.RAW)['tasks']
    scene=read(previous.SCENE/'models.json')
    rows=[]
    files=[Path(__file__),HERE/'FIRST_PHASE.sbatch',SOURCE,MODEL/'verified.json',MODEL/'models.json',MODEL/'frame_hashes.json',
           previous.FIT_LOCK,shared.LOCK,previous.RAW]
    for file,digest in archive['assets'].items():
        p=Path(file)
        assert sha(p)==digest
        files.append(p)
        data=read(p)
        task=data['task']
        raw={r['episode']:r for r in inputs[str(task)]['records']}
        roles={r['name']:r for r in scene[str(task)]}
        for row in data['rows']:
            if row['split']!='validation':
                continue
            episode=row['episode']
            assert raw[episode]['split']=='validation'
            assert row['frame']<=row['contact'] and not roles[row['role']]['fixed']
            rows.append(dict(episode=episode,task=task,target=row['role'],frame=row['frame'],
                             first_contact=row['contact'],xyz=row['target_xyz'],split='validation',
                             raw_demo=raw[episode]['raw_demo']))
    assert len(rows)==len({r['episode'] for r in rows})==70
    trained_tasks={r['task'] for r in read(previous.PLAN)['registered'] if r['split']=='train'}
    assert trained_tasks=={int(t) for t in read(MODEL/'models.json')['leave_task_out']}
    write(LOCK,dict(sources={str(p):sha(p) for p in files},cases=rows,plus_inputs=0,training_updates=0,
                    scope='first planned grasp clean validation, weights fitted exclusively on later-grasp train rows'))
    print('Frozen inference-only transfer check',len(rows),sha(LOCK),flush=True)


def run():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup

    lock=read(LOCK)
    assert all(sha(Path(p))==v for p,v in lock['sources'].items())
    base=read(previous.FIT_LOCK)
    assert all(sha(Path(p))==v for p,v in base['sources'].items())
    model=read(MODEL/'models.json')
    scene=read(previous.SCENE/'models.json')
    items={(int(t),v['name']):v for t,data in scene.items() for v in data}
    allocation=setup()
    out=HERE/f"first_phase_GPU_{allocation['JobId']}"
    out.mkdir()
    cases,digests,traffic=previous.collect(lock['cases'], Vision(),load_calibration(),scene)
    recorded=read(MODEL/'frame_hashes.json')
    assert set(digests).isdisjoint(recorded['train'])
    rows=[]
    for r in cases:
        r['change_evidence']=shared.evidence(r,items[r['task'],r['target']])
        task_fold=model['leave_task_out'].get(str(r['task']),model['pooled'])
        # Tasks absent from the later training set already have an excluded-task fit.
        rows.append(shared.score(r,task_fold,model['pooled']))
    summary={m:dict(mean_cm=float(np.mean([r['error_xy_cm'][m] for r in rows])),
                    over_2cm=sum(r['error_xy_cm'][m]>2 for r in rows),
                    beats_initial=sum(r['error_xy_cm'][m]<r['error_xy_cm']['initial'] for r in rows))
             for m in shared.METHODS}
    write(out/'verified.json',dict(lock=sha(LOCK),rows=rows,summary=summary,frame_hashes=digests,
                                   raw_input_bytes=traffic,plus_inputs=0,training_updates=0,new_policy_rollouts=0))
    print(summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('mode',choices=('freeze','run'))
    freeze() if cli.parse_args().mode=='freeze' else run()
