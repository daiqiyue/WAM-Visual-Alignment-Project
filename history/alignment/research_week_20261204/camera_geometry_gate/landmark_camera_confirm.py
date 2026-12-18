"""Qualify and test the frozen repair router at newly reserved camera starts."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from research_week_20261204.heldout_reporting import confirm_execution as base
from research_week_20261204.heldout_reporting.confirm_report import interval
from . import followup_panel, landmark_repair as calibration, landmark_repair_camera as deployed
from . import landmark_camera_reservation as reservation
from .qualify import HERE, read, sha, write
from .wrist_only.followup_control import qualified_cases


RENDERER_PLAN = HERE/'landmark_camera_renderer_plan.json'
EXECUTION = HERE/'landmark_camera_confirmation_execution.json'
RUNS = HERE/'landmark_camera_confirmation_runs'
OUT = HERE/'landmark_camera_confirmation_verified.json'
PAIRED = HERE/'landmark_repair_camera_paired.json'
ARMS = ('native','router','repair_router')


def verify_files(manifest):
    assert all(sha(Path(p))==v for p,v in manifest['sources'].items())


def qualify():
    assert not EXECUTION.exists()
    fresh = read(reservation.LOCK)
    verify_files(fresh)
    assert fresh['selection_outcomes_read']==fresh['scored_rollouts']==fresh['model_training_inputs']==0
    assert not fresh['reset_verified'] and len(fresh['clean'])==20 and len(fresh['camera'])==40
    explored = read(PAIRED)
    assert explored['lock']==sha(deployed.LOCK) and explored['primary']==sha(deployed.OUT)
    assert explored['groups']['Clean']['net_points']>=0 and explored['groups']['Camera Viewpoints']['net_points']>0
    checked = read(deployed.LOCK)
    camera_proof = read(base.LOCK)
    assert checked['checkpoint']==camera_proof['checkpoint']['digest']
    sources = (Path(__file__),reservation.LOCK,Path(followup_panel.__file__),PAIRED,deployed.LOCK,base.LOCK)
    plan = dict(candidates='reserved_unscored',clean=fresh['clean'],camera=fresh['camera'],
                sources={str(p):sha(p) for p in sources},model_training_inputs=0,policy_rollouts=0)
    if RENDERER_PLAN.exists():
        assert read(RENDERER_PLAN)==plan
    else:
        write(RENDERER_PLAN,plan)
    with patch.object(followup_panel,'PLAN',RENDERER_PLAN):
        followup_panel.reset()
        completed = HERE/f"followup_reset_GPU_{os.environ['SLURM_JOB_ID']}"/'completed.json'
        cases, witnesses = qualified_cases(completed)
    assert set(cases)==set(witnesses)=={r['case_id'] for r in fresh['clean']+fresh['camera']}
    shards = [[cid for cid,case in cases.items() if case['task_index']%2==slot] for slot in (0,1)]
    assert all(len(s)==30 for s in shards)
    dependencies = (*sources, RENDERER_PLAN, completed, completed.with_name('resets.jsonl'),
                    Path(deployed.__file__), Path(checked['calibration']), calibration.LOCK,
                    calibration.WRIST/'models.json', HERE/'landmark_camera_confirmation_protocol.md',
                    HERE/'LANDMARK_CAMERA_CONFIRM.sbatch')
    write(EXECUTION,dict(sources={str(p):sha(p) for p in dependencies},cases=cases,witnesses=witnesses,shards=shards,
                         arms=list(ARMS),checkpoint=camera_proof['checkpoint'],calibration=checked['calibration'],
                         known_camera_names=fresh['known_camera_names'],planned_rollouts=180,plus_training_inputs=0,
                         scored_rollouts_before_lock=0,qualification=str(completed)))
    print('Qualified and locked independent camera confirmation',sha(EXECUTION),flush=True)


def existing(case, witness, digest, checkpoint):
    rows = {}
    for arm in ARMS:
        matches = [base.condition_directory(home,arm)/'verified.json'
                   for home in RUNS.glob(f"GPU_*/{case['case_id']}")]
        found = [p for p in matches if p.is_file()]
        if not found:
            continue
        path, = found
        row = base.renderer.checked_arm(path,case,digest)
        assert row['condition']==arm and row['checkpoint']==checkpoint and row['first']==witness
        if arm=='repair_router':
            decision = read(path.with_name('repair_decision.json'))
            assert decision['receipt_sha256']==sha(path)
            row['repairs'] = decision['altered']
        rows[arm] = row
    if 'router' in rows and rows['router']['choice']=='native':
        base.original.assert_same_trajectory(rows['native'],rows['router'])
    if 'repair_router' in rows:
        assert rows['repair_router']['choice']==rows['router']['choice']
        if not rows['repair_router']['repairs']:
            base.original.assert_same_trajectory(rows['router'],rows['repair_router'])
    return rows


def run(slot):
    plan, identity = read(EXECUTION),sha(EXECUTION)
    verify_files(plan)
    assert plan['plus_training_inputs']==plan['scored_rollouts_before_lock']==0
    assert plan['arms']==list(ARMS)
    chosen = plan['shards'][slot]
    checkpoint = plan['checkpoint']
    repair, settings = read(Path(plan['calibration'])),read(calibration.LOCK)
    wrist = read(calibration.WRIST/'models.json')
    out = RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    done, failed = [], []
    with (RUNS/f'{slot}.lock').open('a') as guard, base.live(checkpoint,out) as (allocation,policy,registration):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ExitStack() as renderers:
            connection = None
            for cid in chosen:
                case, witness = plan['cases'][cid],plan['witnesses'][cid]
                previous = existing(case,witness,identity,checkpoint['digest'])
                if set(previous)==set(ARMS):
                    done.append(cid)
                    continue
                home = out/cid
                home.mkdir()
                try:
                    if connection is None:
                        connection = renderers.enter_context(base.renderer.renderer(out/f'renderer_{len(failed)}',policy.ext.rt.mode))
                    process,pipe = connection
                    first = base.pre_action(pipe,case,witness)
                    assert first==witness
                    for arm in ARMS:
                        if arm in previous:
                            continue
                        dest = base.condition_directory(home,arm)
                        method = 'native' if arm=='native' else 'router'
                        initial = None if arm=='native' else previous['native']['first_packet']
                        decision = {}
                        with ExitStack() as hooks:
                            if arm=='repair_router':
                                hooks.enter_context(deployed.deployed(policy,wrist,repair,settings,decision))
                            trial = base.run_arm(case,first,arm,method,initial,policy,registration,process,pipe,
                                                 dest,identity,checkpoint['digest'])
                        if arm=='repair_router':
                            assert trial['choice']==previous['router']['choice']
                            assert bool(decision)==(trial['choice']=='retrieval')
                            if not decision.get('altered'):
                                base.original.assert_same_trajectory(previous['router'],trial)
                            write(dest/'repair_decision.json',dict(receipt_sha256=sha(dest/'verified.json'),
                                                                  altered=decision.get('altered',[])))
                        previous[arm] = trial
                        print('Verified independent camera receipt',cid,arm,flush=True)
                    assert set(existing(case,witness,identity,checkpoint['digest']))==set(ARMS)
                    done.append(cid)
                except Exception:
                    failed.append(cid)
                    write(home/'infrastructure_error.json',dict(case=cid,error=traceback.format_exc(),preserved_arms=sorted(previous)))
                    print('Independent camera preflight or receipt problem',cid,flush=True)
                    renderers.close()
                    connection = None
    write(out/'completed.json',dict(lock=identity,job=allocation['JobId'],slot=slot,cases=done,failures=failed))
    assert not failed and set(done)==set(chosen),failed


def report():
    plan,identity = read(EXECUTION),sha(EXECUTION)
    verify_files(plan)
    rows = []
    for cid,case in plan['cases'].items():
        scores = existing(case,plan['witnesses'][cid],identity,plan['checkpoint']['digest'])
        assert set(scores)==set(ARMS)
        rows.append(dict(case=cid,category=case['category'],task=case['task_index'],
                         previously_recorded_name=cid in plan['known_camera_names'],
                         actor=scores['repair_router']['choice'],updated=bool(scores['repair_router']['repairs']),
                         receipts={a:scores[a]['receipt'] for a in ARMS},**{a:int(scores[a]['success']) for a in ARMS}))
    groups = {}
    for cohort in ('Clean','Camera Viewpoints','Unrecorded camera names'):
        data = [r for r in rows if r['category']==cohort or (cohort=='Unrecorded camera names' and
                                                           r['category']=='Camera Viewpoints' and not r['previously_recorded_name'])]
        reference = 'router'
        groups[cohort] = dict(n=len(data),successes={a:sum(r[a] for r in data) for a in ARMS},
                              wins=sum(r['repair_router']>r[reference] for r in data),
                              losses=sum(r['repair_router']<r[reference] for r in data),
                              delta_points=100*float(np.mean([r['repair_router']-r[reference] for r in data])),
                              updated=sum(r['updated'] for r in data),
                              task_cluster_interval=interval(data,lambda r:r['repair_router']-r[reference]))
    write(OUT,dict(lock=identity,groups=groups,rows=rows,actual_trajectories=3*len(rows),plus_training_inputs=0))
    print('Verified independent confirmation',groups,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('qualify','run','report'))
    parser.add_argument('slot',nargs='?',type=int,choices=(0,1))
    args = parser.parse_args()
    if args.mode=='qualify':
        qualify()
    elif args.mode=='report':
        report()
    else:
        assert args.slot is not None
        run(args.slot)
