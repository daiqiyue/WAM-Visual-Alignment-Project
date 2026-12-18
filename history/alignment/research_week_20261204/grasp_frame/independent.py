"""Independent Long evaluation of the clean-trained near-grasp translation."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting import confirm_execution as base
from ..heldout_reporting import confirmation_headless_adapter as adapter
from ..heldout_reporting.confirm_report import gap_interval, interval
from . import development, fresh_reservation, visual
from .live_policy import GraspFramePolicy


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'independent_lock.json'
RUNS = HERE / 'independent_runs'
RESULT = HERE / 'independent_verified.json'
ARMS = ('native', 'router', 'pinch_proprio_xyz')


def freeze(physical):
    assert not RUNS.exists()
    development_result = HERE / 'development_verified.json'
    selected = read(development_result)
    assert selected['lock'] == sha(development.LOCK) and selected['new_scored_rollouts'] == 76
    assert selected['independent_rollouts'] == selected['plus_training_inputs'] == 0
    observed = selected['counts']
    assert observed['exposed_ood']['pinch_proprio_xyz'] - observed['exposed_ood']['router'] >= 3
    assert observed['clean']['router'] - observed['clean']['pinch_proprio_xyz'] <= 1
    reserved = fresh_reservation.OUTPUT
    manifest, checks = read(reserved), read(physical)
    assert checks['manifest'] == sha(reserved) and checks['passed'] == 160
    assert checks['scored_rollouts'] == checks['policy_actions'] == checks['plus_training_inputs'] == 0
    assert manifest['scoring_outcomes_used'] == manifest['policy_rollouts'] == 0
    records = {c['case_id']: c for c in manifest['records']}
    assert records.keys() == checks['checks'].keys()
    assert not records.keys() & read(development.LOCK)['records'].keys()
    for cid, case in records.items():
        match = checks['checks'][cid]
        assert match['category'] == case['category'] and match['exact_repetitions'] == 2
    files = (Path(__file__), HERE / 'INDEPENDENT.sbatch', HERE / 'independent_protocol.md', visual.LOCK,
             HERE / 'live_policy.py', Path(adapter.__file__), Path(base.__file__), development_result,
             reserved, physical, Path(read(development.LOCK)['heads']), *base.shared_sources())
    write(LOCK, dict(sources={str(p): sha(p) for p in files}, records=records, physical=str(physical),
                     checkpoint=manifest['checkpoint'], weights=read(development.LOCK)['heads'],
                     comparisons=list(ARMS), plus_training_inputs=0, final_scored_before_lock=0,
                     candidate_selection='Development-qualified proprioceptive near-grasp translation',
                     planned_policy_rollouts=480, distinct_raw_states=manifest['independent_raw_states'],
                     warmup=10, seed=7, step_limit=520))


def existing(root, case, method, lock):
    path = base.condition_directory(root / case['case_id'], method) / 'verified.json'
    valid = sorted(RUNS.glob(f'GPU_*/{path.relative_to(root)}'))
    if not valid:
        return None
    record, = valid
    receipt = base.renderer.checked_arm(record, case, sha(LOCK))
    assert receipt['checkpoint'] == lock['checkpoint']['digest'] and receipt['method'] == method
    return receipt


def run(task):
    lock = base.checked(LOCK)
    checks = read(Path(lock['physical']))['checks']
    heads = read(Path(lock['weights']))
    assert heads['lock'] == sha(visual.LOCK)
    train = [r for r in visual.clean_rows(read(Path(read(visual.LOCK)['label_proof']))) if r['split'] == 'train']
    home = RUNS / f"GPU_{os.environ['SLURM_JOB_ID']}"
    home.mkdir(parents=True)
    failures, completed = [], []
    with patch.object(base, 'ConfirmationPolicy', GraspFramePolicy):
        with base.live(lock['checkpoint'], home) as (alloc, policy, registration):
            policy.configure(heads, train)
            with ExitStack() as session:
                worker = None
                for cid, spec in sorted(lock['records'].items()):
                    if spec['task_index'] != task:
                        continue
                    data = checks[cid]
                    case = dict(spec, CPU_warm_physics_sha256=data['physics'])
                    receipts = {arm:r for arm in ARMS if (r := existing(home, case, arm, lock)) is not None}
                    cell = home / cid
                    cell.mkdir()
                    try:
                        if len(receipts) != len(ARMS):
                            if worker is None:
                                worker = session.enter_context(base.renderer.renderer(home/f'renderer_{len(failures)}', policy.ext.rt.mode))
                            proc, pipe = worker
                            witness = dict(post_warmup_simulator_state_sha256=data['physics'], robot=data['robot'],
                                           noise_code=data['noise'], goal_before_policy=False)
                            canonical = adapter.pre_action(pipe, case, witness)
                            assert all(r['first'] == canonical for r in receipts.values())
                            for arm in ARMS:
                                if arm in receipts:
                                    continue
                                first = receipts['native']['first_packet'] if receipts else None
                                place = base.condition_directory(cell, arm)
                                receipts[arm] = base.run_arm(case, canonical, arm, arm, first, policy, registration,
                                                             proc, pipe, place, sha(LOCK), lock['checkpoint']['digest'])
                                if arm == 'pinch_proprio_xyz':
                                    report = policy.grasp_report
                                    if report and report['changed_packets']:
                                        original = Path(receipts['router']['receipt']).with_name('actions.npy')
                                        before = report['begin']
                                        expected = np.load(original, allow_pickle=False)
                                        actual = np.load(place / 'actions.npy', allow_pickle=False)
                                        np.testing.assert_array_equal(actual[:before], expected[:before])
                                    else:
                                        assert receipts[arm]['assets']['actions.npy'] == receipts['router']['assets']['actions.npy']
                                    write(place / 'grasp_effect.json', dict(report=report, selection=receipts[arm]['choice']))
                        for arm in ARMS[1:]:
                            if receipts[arm]['choice'] == 'native':
                                assert receipts[arm]['assets']['actions.npy'] == receipts['native']['assets']['actions.npy']
                        assert receipts['router']['choice'] == receipts['pinch_proprio_xyz']['choice']
                        completed.append(cid)
                        print('Verified independent Long triple', cid, flush=True)
                    except Exception:
                        failures.append(cid)
                        write(cell/'infrastructure_error.json', dict(case=cid, traceback=traceback.format_exc(), scored=False))
                        session.close()
                        worker = None
    assert len(completed) + len(failures) == 16
    write(home/'completed.json', dict(lock=sha(LOCK), task=task, completed=completed, failures=failures, job=alloc['JobId']))
    assert not failures, failures


def compare(rows, original, candidate):
    diff = lambda r: r[candidate] - r[original]
    return dict(net_percent_points=100*sum(map(diff,rows))/len(rows),
                gains=sum(diff(r)>0 for r in rows), losses=sum(diff(r)<0 for r in rows),
                task_cluster_interval=interval(rows,diff))


def report():
    lock = base.checked(LOCK)
    checks = read(Path(lock['physical']))['checks']
    rows=[]
    for cid, spec in sorted(lock['records'].items()):
        case=dict(spec, CPU_warm_physics_sha256=checks[cid]['physics'])
        found={arm:existing(RUNS/'index',case,arm,lock) for arm in ARMS}
        assert all(found.values())
        assert found['pinch_proprio_xyz']['first_packet'] == found['router']['first_packet']
        if found['router']['choice'] == 'native':
            assert found['router']['first_packet'] == found['native']['first_packet']
        assert all(r['first'] == found['native']['first'] for r in found.values())
        effect_path=Path(found['pinch_proprio_xyz']['receipt']).with_name('grasp_effect.json')
        effect=read(effect_path)
        assert effect['selection'] == found['router']['choice'] == found['pinch_proprio_xyz']['choice']
        if not effect['report'] or not effect['report']['changed_packets']:
            assert found['router']['assets']['actions.npy'] == found['pinch_proprio_xyz']['assets']['actions.npy']
        values={arm:int(r['success']) for arm,r in found.items()}
        rows.append(dict(case=cid, task=case['task_index'], category=case['category'], **values,
                         receipts={arm:r['receipt'] for arm,r in found.items()}, grasp_effect=effect))
    assert len(rows)*len(ARMS)==lock['planned_policy_rollouts']
    subsets={c:[r for r in rows if r['category']==c] for c in {r['category'] for r in rows}}
    assert all(len(v)==20 for v in subsets.values())
    subsets['OOD seven']=[r for r in rows if r['category']!='Clean']
    subsets['OOD visual and physical']=[r for r in rows if r['category'] not in ('Clean','Language Instructions')]
    clean=subsets['Clean']
    candidate='pinch_proprio_xyz'
    metrics={}
    for name, group in subsets.items():
        successes={a:sum(r[a] for r in group) for a in ARMS}
        gaps={a:100*(sum(r[a] for r in clean)/len(clean)-successes[a]/len(group)) for a in ARMS}
        metrics[name]=dict(cases=len(group), successes=successes, gaps_to_clean_pp=gaps,
            versus_native=compare(group,'native',candidate), versus_router=compare(group,'router',candidate))
        if name.startswith('OOD'):
            metrics[name]['gap_intervals']={a:gap_interval(clean,group,a) for a in ARMS}
    practical=metrics['OOD seven']
    established=dict(gain_at_least_10=practical['versus_native']['net_percent_points']>=10,
        gap_at_most_10=practical['gaps_to_clean_pp'][candidate]<=10,
        clean_loss_at_most_5=metrics['Clean']['versus_native']['net_percent_points']>=-5)
    table=HERE/'independent_paired.csv'
    with table.open('x',newline='') as file:
        columns=['case','task','category',*ARMS]
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write(RESULT,dict(lock=sha(LOCK),rows=rows,metrics=metrics,practical_thresholds=established,
                       policy_rollouts=len(rows)*len(ARMS), plus_training_inputs=0, paired_csv=sha(table)))
    print('Independent official Long results',metrics['Clean'],practical,established,flush=True)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','report'))
    p.add_argument('--physical',type=Path)
    p.add_argument('--task',type=int)
    a=p.parse_args()
    if a.mode=='freeze':
        freeze(a.physical.resolve())
    elif a.mode=='run':
        run(a.task)
    else:
        report()
