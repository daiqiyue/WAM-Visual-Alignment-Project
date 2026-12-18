"""Deploy landmark repair on the fixed, exposed Long camera cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from research_week_20261204.clean_appearance_router import certified_replica_renderer as certified
from research_week_20261204.heldout_reporting import confirm_execution as confirm
from research_week_20261204.scene_retrieval_alignment import direct as retrieval
from . import landmark_repair as repair
from .canonical_view import control as reference
from .qualify import read, sha, write
from .wrist_only.distillation import verify_manifest


HERE = repair.HERE
LOCK = HERE/'landmark_repair_camera_lock.json'
RUNS = HERE/'landmark_repair_camera_runs'
OUT = HERE/'landmark_repair_camera_verified.json'


def freeze(folder):
    proof = folder/'verified.json'
    validated = read(proof)
    assert validated['lock']==sha(repair.LOCK) and validated['screen_passed'] and validated['plus_inputs']==0
    assert validated['train']==308 and validated['validation']==70
    fitted = folder/'calibration.json'
    assert sha(fitted)==validated['calibration'] and sha(folder/'clean_validation.json')==validated['validation_sha256']
    old, baseline, _, cases, witnesses, pipeline = reference.inputs('fresh')
    results = read(reference.INDEPENDENT)
    assert results['lock']==sha(reference.LOCK) and results['new_scored_rollouts']==180 and results['plus_training_inputs']==0
    indexed = {r['case']:r for r in results['rows']}
    assert len(cases)==len(indexed)==60 and set(cases)==set(indexed)==set(witnesses)
    records = {}
    sources = [Path(__file__),HERE/'LANDMARK_REPAIR_CAMERA.sbatch',HERE/'landmark_repair_camera_protocol.md',
               repair.LOCK,proof,fitted,reference.LOCK,reference.INDEPENDENT,certified.CERTIFICATE,
               Path(certified.__file__),Path(retrieval.__file__)]
    for cid, case in cases.items():
        refs = {}
        for arm in ('native','retrieval'):
            path = Path(indexed[cid][arm]['receipt'])
            archived = read(path)
            assert archived['execution']==results['lock'] and archived['first']==witnesses[cid]
            assert archived['choice']==archived['arm']==arm and archived['case']==cid
            refs[arm] = str(path)
            sources.append(path)
        records[cid] = dict(case=case,first=witnesses[cid],references=refs)
    assert old['checkpoint']==pipeline['checkpoint']
    write(LOCK,dict(sources={str(p):sha(p) for p in dict.fromkeys(sources)},cases=records,
                    checkpoint=pipeline['checkpoint'],calibration=str(fitted),plus_training_inputs=0,
                    planned_rollouts=60,prior_results_exposed=True))
    print('Frozen direct comparison',sha(LOCK),flush=True)


@contextmanager
def deployed(policy, wrist_heads, fitted, settings, observation):
    """Intercept only the two geometry functions used during the first retrieval packet."""
    original_grid, original_posterior = retrieval.teacher_grid,retrieval.posterior
    cached = {}

    def grid(model,current,projection):
        assert not cached and projection.shape==(768,64)
        wide = original_grid(model,current,projection)
        cached.update(wide=wide.reshape(2,14,14,64).cpu().numpy(),task=str(policy.names[current.instruction]))
        return wide

    def posterior(narrow, pose, camera, joint):
        task = cached['task']
        original, directions = original_posterior(narrow,pose,camera,joint)
        measurements = repair.estimates(cached['wide'],narrow,pose,camera,joint,wrist_heads[task],(0,0))
        np.testing.assert_allclose([d['joint'] for d in measurements],original,rtol=0,atol=1e-12)
        repaired, scores = repair.fused(measurements,fitted['calibrations'][task],fitted['threshold'],settings)
        changed = [(i,item['name'],float(s)) for i,(item,s) in enumerate(zip(measurements,scores,strict=True)) if s>fitted['threshold']]
        result = original.copy()
        for i,_,_ in changed:
            result[i] = repaired[i]
        observation.update(task=task, altered=[dict(name=name,score=weight) for _,name,weight in changed],
                           max_score=max(scores))
        return result,directions

    with patch.object(retrieval,'teacher_grid',grid), patch.object(retrieval,'posterior',posterior):
        yield


def existing(cid, cell, identity):
    paths = list(RUNS.glob(f'GPU_*/{cid}/repair/retrieval/verified.json'))
    if not paths:
        return None
    path, = paths
    record = reference.camera.runner.checked_arm(path,cell['case'],identity)
    assert record['first']==cell['first'] and record['choice']=='retrieval'
    assert record['variant']=='landmark_repair' and type(record['repair']['altered']) is list
    if not record['repair']['altered']:
        earlier = read(Path(cell['references']['retrieval']))
        assert record['assets']['actions.npy']==earlier['assets']['actions.npy']
        assert record['success']==earlier['success']
    return record


def report(plan, identity):
    rows = []
    for cid,cell in plan['cases'].items():
        result = existing(cid,cell,identity)
        assert result is not None
        old = {a:int(read(Path(p))['success']) for a,p in cell['references'].items()}
        rows.append(dict(case=cid,category=cell['case']['category'],task=cell['case']['task_index'],**old,
                         repair=int(result['success']),decision=result['repair'],receipt=result['receipt']))
    groups = {}
    for category in ('Clean','Camera Viewpoints'):
        subset=[r for r in rows if r['category']==category]
        wins = [r['case'] for r in subset if r['repair']>r['retrieval']]
        losses = [r['case'] for r in subset if r['repair']<r['retrieval']]
        groups[category]=dict(n=len(subset),triggered=sum(bool(r['decision']['altered']) for r in subset),
                              successes={k:sum(r[k] for r in subset) for k in ('native','retrieval','repair')},
                              wins=wins,losses=losses)
    assert groups['Clean']['n']==20 and groups['Camera Viewpoints']['n']==40
    write(OUT,dict(lock=identity,groups=groups,rows=rows,new_rollouts=len(rows),plus_training_inputs=0,
                   prior_results_exposed=True))
    print('Verified direct camera comparison',groups,flush=True)


def run():
    import torch

    plan, identity = read(LOCK),sha(LOCK)
    verify_manifest(plan)
    _, baseline, _, cases, _, pipeline = reference.inputs('fresh')
    assert pipeline['checkpoint']==plan['checkpoint'] and cases.keys()==plan['cases'].keys()
    allocation = reference.camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    result_directory = RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    result_directory.mkdir(parents=True)
    fitted, settings = read(Path(plan['calibration'])),read(repair.LOCK)
    heads = read(repair.WRIST/'models.json')
    failures, done = [], []
    certified_worker = partial(certified.worker,certificate=str(certified.CERTIFICATE),digest=sha(certified.CERTIFICATE))
    runner = reference.camera.runner
    with (RUNS/'run.lock').open('a') as guard,torch.no_grad(),reference.camera.policy_for(pipeline,baseline['threshold']) as policy:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.object(runner,'render_worker',certified_worker),ExitStack() as sessions:
            connection = None
            for cid,cell in plan['cases'].items():
                if existing(cid,cell,identity) is not None:
                    done.append(cid)
                    continue
                home = result_directory/cid
                home.mkdir()
                try:
                    if connection is None:
                        connection = sessions.enter_context(runner.renderer(result_directory/f'renderer_{len(failures)}',policy.ext.rt.mode))
                    process,pipe = connection
                    case, witness = cell['case'],cell['first']
                    first = confirm.pre_action(pipe,case,witness)
                    assert first==witness
                    dest = home/'repair'/'retrieval'
                    dest.mkdir(parents=True)
                    policy.case, policy.dest, policy.arm_under_test = case,dest,'retrieval'
                    policy.first_native = read(Path(cell['references']['native']))['first_packet']
                    policy.expected_start = dict(observation={k:first[k] for k in runner.OBSERVATION},
                                                 physics=case['CPU_warm_physics_sha256'],raw=case['raw_float64_sha256'])
                    decision = {}
                    with deployed(policy,heads,fitted,settings,decision):
                        result = runner.old.run_trial(policy,process,pipe,dict(case=case,first=first),dest)
                    assert policy.choice=='retrieval' and decision
                    record = dict(execution=identity,case=cid,arm='retrieval',variant='landmark_repair',
                                  first=first,first_packet=runner.packet_trace(dest/'action_trace.jsonl',result['steps']),
                                  choice='retrieval',steps=result['steps'],success=result['success'],reason=result['termination_reason'],
                                  repair=decision,assets={key:sha(dest/key) for key in runner.ARTIFACTS})
                    write(dest/'verified.json',record)
                    assert existing(cid,cell,identity) is not None
                    done.append(cid)
                    print('Verified camera repair',cid,len(decision['altered']),flush=True)
                except Exception:
                    failures.append(cid)
                    write(home/'infrastructure_error.json',dict(case=cid,error=traceback.format_exc()))
                    print('Camera repair infrastructure or verification problem',cid,flush=True)
                    sessions.close()
                    connection = None
    write(result_directory/'completed.json',dict(lock=identity,job=allocation['JobId'],completed=done,failures=failures))
    assert not failures and len(done)==plan['planned_rollouts'],failures
    report(plan,identity)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run'))
    cli.add_argument('--fit',type=Path)
    args = cli.parse_args()
    if args.mode=='freeze':
        assert args.fit is not None
        freeze(args.fit.absolute())
    else:
        run()
