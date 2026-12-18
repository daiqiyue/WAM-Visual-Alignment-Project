"""Measure the original router with training-mean layout in its retrieval branch."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from research_week_20261204.scene_retrieval_alignment import direct as retrieval
from . import confirm_execution as confirm
from . import order_replication as replica


HERE = replica.HERE
LOCK = HERE/'mean_layout_control_lock.json'
RUNS = HERE/'mean_layout_control_runs'
SCOPES = ('pilot', '0', '1')
CONTROL = 'mean_layout'
read, sha, write = confirm.read, confirm.sha, confirm.write


def freeze():
    assert not LOCK.exists() and not RUNS.exists()
    parent = read(replica.LOCK)
    parent_confirmation = read(confirm.LOCK)
    assert parent['parent']==sha(confirm.LOCK) and parent['cases']==parent_confirmation['records']
    assert parent['checkpoints'].keys()=={'1','2'} and parent['optimizer_updates']==parent['plus_training_inputs']==0
    old = read(replica.REPORT)
    assert old['lock']==parent['parent'] and old['true_rollouts']==480
    cases, refs = parent['cases'], parent['references']
    assert refs.keys()==cases.keys()
    active = sorted(cid for cid in cases if refs[cid]['router_actor']=='retrieval')
    inactive = sorted(set(cases)-set(active))
    assert len(cases)==160 and len(active)==111
    pilot = [next(cid for cid in active if cases[cid]['case']['category']==cat) for cat in ('Clean','Background Textures')]
    pilot.append(next(cid for cid in inactive if cases[cid]['case']['category']=='Clean'))
    remaining = sorted(set(active)-set(pilot),key=lambda cid: (cases[cid]['case']['category'],cases[cid]['case']['task_index'],cid))
    shards = dict(zip(SCOPES,(pilot,remaining[::2],remaining[1::2])))
    assert sum(map(len,shards.values()))==len(active)+1 and len(set(pilot)&set(inactive))==1
    relevant = (*confirm.shared_sources(), replica.LOCK, replica.REPORT, confirm.LOCK,
                Path(retrieval.__file__), HERE/'mean_layout_control_protocol.md', Path(__file__),
                HERE/'MEAN_LAYOUT_CONTROL.sbatch',HERE/'mean_layout_control_report.py',HERE/'MEAN_LAYOUT_CONTROL_REPORT.sbatch')
    write(LOCK,dict(sources={str(p):sha(p) for p in dict.fromkeys(relevant)}, baseline=sha(replica.LOCK),
                    checkpoint=parent_confirmation['checkpoint'],shards=shards,active=active,inactive=inactive,
                    new_trajectories=len(active)+1, reused_native_cases=len(inactive)-1,plus_training_inputs=0,
                    optimizer_updates=0,scope='post-confirmation mechanism analysis on the complete exposed panel'))
    print('Locked mean-layout control',sha(LOCK),'active',len(active),'pilot',pilot,flush=True)


def task_mean(posterior, observed):
    """Feed training means to the unchanged chooser and retargeter."""
    def replace(grid, pose, cameras, model):
        assert not observed
        visual, _ = posterior(grid,pose,cameras,model)
        mean = np.asarray([item['mean'] for item in model])
        assert mean.shape==visual.shape and np.isfinite(mean).all()
        observed.update(visual=visual,mean=mean)
        return mean,np.zeros((len(mean),2,3),dtype=mean.dtype)
    return replace


def reference(parent, cid):
    ref = parent['references'][cid]
    records = {}
    for arm, path in ref['files'].items():
        p = Path(path)
        assert sha(p)==parent['sources'][str(p)]
        item = read(p)
        assert item['execution']==parent['parent'] and item['case']==cid and item['first']==ref['first']
        records[arm] = dict(item, receipt=str(p))
    assert records['native']['choice']=='native' and records['router']['choice']==ref['router_actor']
    return records


def existing(case, cid, identity, checkpoint, original):
    trials = list(RUNS.glob(f'GPU_*/{cid}/{CONTROL}/router/verified.json'))
    if not trials:
        return None
    path, = trials
    record = confirm.renderer.checked_arm(path,case,identity)
    assert record['checkpoint']==checkpoint and record['condition']==CONTROL and record['method']=='router'
    old = original['router']
    assert record['first']==old['first'] and record['choice']==old['choice'] and record['score']==old['score']
    source = path.with_name('layout_input.json')
    layout = read(source)
    assert layout['verified_receipt']==sha(path)
    if record['choice']=='native':
        assert layout['visual_donor'] is None and layout['mean_donor'] is None
        confirm.original.assert_same_trajectory(old,record)
    else:
        assert type(layout['visual_donor']) is int and type(layout['mean_donor']) is int
    return dict(record,layout=layout,layout_input=str(source))


def run(scope):
    plan, identity = confirm.checked(LOCK),sha(LOCK)
    parent = read(replica.LOCK)
    assert sha(replica.LOCK)==plan['baseline']
    checkpoint = plan['checkpoint']
    output = RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir(parents=True)
    completed, failures = [], []
    with (RUNS/f'{scope}.lock').open('a') as guard,confirm.live(checkpoint,output) as (allocation,policy,registration):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        posterior = retrieval.posterior
        with ExitStack() as session:
            connection = None
            for cid in plan['shards'][scope]:
                case = parent['cases'][cid]['case']
                original = reference(parent,cid)
                if existing(case,cid,identity,checkpoint['digest'],original) is not None:
                    completed.append(cid)
                    continue
                home = output/cid
                home.mkdir()
                try:
                    if connection is None:
                        connection = session.enter_context(confirm.renderer.renderer(output/f'renderer_{len(failures)}',policy.ext.rt.mode))
                    process,pipe = connection
                    baseline = original['router']
                    canonical = confirm.pre_action(pipe,case,baseline['first'])
                    assert canonical==baseline['first']
                    dest = confirm.condition_directory(home,CONTROL)
                    observed = {}
                    with patch.object(retrieval,'posterior',task_mean(posterior,observed)):
                        trial = confirm.run_arm(case,canonical,CONTROL,'router',original['native']['first_packet'],
                                                policy,registration,process,pipe,dest,identity,checkpoint['digest'])
                    assert trial['choice']==baseline['choice'] and trial['score']==baseline['score']
                    measurement = dict(visual_donor=None,mean_donor=None,both_layouts=None)
                    if trial['choice']=='retrieval':
                        assert observed.keys()=={'visual','mean'}
                        np.testing.assert_array_equal(policy.target,observed['mean'])
                        task = policy.names[canonical['instruction']]
                        shadow = retrieval.choose(policy.bank[task],policy.initial_pose,observed['visual'])
                        measurement.update(visual_donor=int(shadow['e']),mean_donor=int(policy.selected['e']),
                                           both_layouts={k:v.tolist() for k,v in observed.items()})
                    else:
                        assert not observed
                        confirm.original.assert_same_trajectory(baseline,trial)
                    write(dest/'layout_input.json',dict(measurement,verified_receipt=sha(Path(trial['receipt']))))
                    assert existing(case,cid,identity,checkpoint['digest'],original) is not None
                    print('Verified layout control',scope,cid,trial['choice'],flush=True)
                    completed.append(cid)
                except Exception:
                    failures.append(cid)
                    write(home/'infrastructure_error.json',dict(case=cid,error=traceback.format_exc(),
                                                                wrote_policy_receipt=(home/CONTROL/'router'/'verified.json').is_file()))
                    print('Layout control infrastructure or verification problem',scope,cid,flush=True)
                    session.close()
                    connection = None
    write(output/'completed.json',dict(lock=identity,scope=scope,completed=completed,failures=failures,job=allocation['JobId']))
    assert not failures and set(completed)==set(plan['shards'][scope]),failures


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run'))
    cli.add_argument('scope',nargs='?',choices=SCOPES)
    args = cli.parse_args()
    if args.mode=='freeze':
        freeze()
    else:
        assert args.scope is not None
        run(args.scope)
