"""Compare the frozen first-grasp return on newly reserved official starts."""

from argparse import ArgumentParser
from collections import Counter
import csv
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct
from .reserve import HERE, OUTPUT, WEEK


LOCK = HERE / "execution.json"
RUNS = HERE / "runs"
ARMS = ("native", "router", "guarded")
CONTRACT = ("simulator_success", "520_step_limit")


def freeze(physical):
    manifest, proof = read(OUTPUT), read(physical)
    gate = direct.contract()
    assert manifest["checkpoint"] == gate["checkpoint"]
    assert proof["manifest"] == sha(OUTPUT) and proof["passed"] == len(manifest["records"]) == 159
    assert proof["scored_rollouts"] == proof["policy_actions"] == proof["plus_training_inputs"] == 0
    assert all(sha(Path(p)) == h for p, h in manifest["sources"].items())
    records = {}
    for case in manifest["records"]:
        cid = case["case_id"]
        start = proof["checks"][cid]
        assert start["case"] == cid and start["exact_repetitions"] == 2 and start["noise"] == case["expected_noise_code"]
        records[cid] = dict(case=dict(case, CPU_warm_physics_sha256=start["physics"]),
                            witness=dict(post_warmup_simulator_state_sha256=start["physics"], robot=start["robot"],
                                         noise_code=start["noise"], goal_before_policy=False))
    assert records.keys() == proof["checks"].keys()
    smoke = [min(k for k,v in records.items() if v["case"]["category"] == category)
             for category in ("Clean", "Camera Viewpoints")]
    files = (OUTPUT, physical, Path(__file__), HERE/"protocol.md", HERE/"GPU.sbatch", direct.LOCK,
             Path(direct.__file__), WEEK/"heldout_reporting/confirm_execution.py",
             WEEK/"heldout_reporting/confirmation_headless_adapter.py")
    write(LOCK, dict(sources={str(p):sha(p) for p in files}, records=records, smoke=smoke,
                     by_category=proof['by_category'],
                     checkpoint=gate["checkpoint"], plus_training_inputs=0, seed=7, warmup=10,
                     step_limit=520, policy_scores_seen_before_lock=0))


def checked():
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in plan["sources"].items())
    assert plan["plus_training_inputs"] == plan["policy_scores_seen_before_lock"] == 0
    return plan


def smoke():
    from ..heldout_reporting import confirm_execution as actor, confirmation_headless_adapter as adapter

    plan = checked()
    out = HERE/f"smoke_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rows = []
    with actor.live(plan["checkpoint"],out) as (_,policy,_):
        with actor.renderer.renderer(out/"renderer",policy.ext.rt.mode) as (_,pipe):
            for cid in plan["smoke"]:
                row = plan["records"][cid]
                observed = adapter.pre_action(pipe,row["case"],row["witness"])
                assert all(observed[k] == v for k,v in row["witness"].items())
                rows.append(dict(case=cid,first=observed))
    write(out/"verified.json",dict(lock=sha(LOCK),rows=rows,policy_actions=0,plus_training_inputs=0))
    print("New Long RGB smoke complete", [r["case"] for r in rows], flush=True)


def recorded(cid, arm):
    name = 'native' if arm == 'native' else f'{arm}/router'
    paths = list(RUNS.glob(f'GPU_*/{cid}/{name}/verified.json'))
    if not paths:
        return None
    p, = paths
    r = read(p)
    assert r["execution"] == sha(LOCK) and r["case"] == cid and r["condition"] == arm
    assert r["reason"] in CONTRACT and r["success"] == (r["reason"] == CONTRACT[0])
    assert all(sha(p.with_name(file)) == h for file,h in r["assets"].items())
    return dict(r,receipt=str(p))


def effects(cid):
    paths = list(RUNS.glob(f'GPU_*/{cid}/observed_gate.json'))
    if not paths:
        return None
    p, = paths
    state = read(p)
    assert state['lock'] == sha(LOCK) and state['case'] == cid
    return state


def verify_pair(router, candidate, expected):
    assert router['first'] == candidate['first'] and router['choice'] == candidate['choice'] == 'retrieval'
    tick = expected['switch']
    before = np.load(Path(router['receipt']).with_name('actions.npy'),allow_pickle=False)
    after = np.load(Path(candidate['receipt']).with_name('actions.npy'),allow_pickle=False)
    assert len(before) > tick and len(after) > tick
    np.testing.assert_array_equal(before[:tick],after[:tick])


def certificate(candidate, expected):
    receipt = Path(candidate['receipt'])
    proof = read(receipt.with_name('guard_certificate.json'))
    assert proof['receipt'] == sha(receipt) and proof['switch'] == expected['switch']
    assert proof['monitor'] == expected['monitor'] and proof['observation'] == expected['observation']


def clustered_rate(rows, statistic, draws):
    distribution = [[statistic(r) for r in rows if r['task'] == t] for t in range(10)]
    counts = np.asarray([len(group) for group in distribution])
    sums = np.array([sum(group) for group in distribution])
    assert np.all(counts > 0)
    return 100*sums[draws].sum(axis=1)/counts[draws].sum(axis=1)


def bounds(samples):
    return np.quantile(samples,[.025,.975]).tolist()


def run(task):
    from ..heldout_reporting import confirm_execution as actor, confirmation_headless_adapter as adapter

    plan = checked()
    proof, = HERE.glob('smoke_GPU_*/verified.json')
    assert read(proof)['lock'] == sha(LOCK) and read(proof)['policy_actions'] == 0
    identity = sha(LOCK)
    out = RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    with actor.live(plan['checkpoint'],out) as (allocation,policy,registration):
        actual_guard = direct.LiveGuard(policy,actor.renderer.old.Policy.action)
        original_action = policy.action

        def unchanged(_policy, current, seed):
            return original_action(current,seed)

        audit_gate = direct.LiveGuard(policy,unchanged)
        with actor.renderer.renderer(out/'renderer',policy.ext.rt.mode) as (process,pipe):
            for cid,row in sorted(plan['records'].items()):
                case,witness = row['case'],row['witness']
                if case['task_index'] != task:
                    continue
                native,router,guarded = (recorded(cid,a) for a in ARMS)
                expected = effects(cid)
                if router is not None:
                    assert expected is not None and expected['router_digest'] == sha(Path(router['receipt']))
                    if expected['switch'] is None or guarded is not None:
                        continue
                first = adapter.pre_action(pipe,case,witness)
                assert all(r is None or first == r['first'] for r in (native,router,guarded))

                def execute(condition, method, first_native):
                    dest = actor.condition_directory(out/cid,condition)
                    return actor.run_arm(case,first,condition,method,first_native,policy,registration,
                                         process,pipe,dest,identity,plan['checkpoint']['digest'])

                if native is None:
                    native = execute('native','native',None)
                if router is None:
                    audit_gate.reset()
                    with patch.object(policy,'action',audit_gate):
                        router = execute('router','router',native['first_packet'])
                    expected = dict(lock=identity,case=cid,switch=audit_gate.switch,monitor=audit_gate.monitor,
                                    observation=audit_gate.check_observation,router_digest=sha(Path(router['receipt'])))
                    write(out/cid/'observed_gate.json',expected)
                    if router['choice'] == 'native':
                        assert router['assets']['actions.npy'] == native['assets']['actions.npy']
                if expected['switch'] is not None:
                    assert router['choice'] == 'retrieval'
                    assert adapter.pre_action(pipe,case,first) == first
                    actual_guard.reset()
                    with patch.object(policy,'action',actual_guard):
                        guarded = execute('guarded','router',native['first_packet'])
                    assert actual_guard.switch == expected['switch'] and actual_guard.monitor == expected['monitor']
                    np.testing.assert_array_equal(actual_guard.check_observation,expected['observation'])
                    verify_pair(router,guarded,expected)
                    receipt = Path(guarded['receipt'])
                    write(receipt.with_name('guard_certificate.json'),
                          dict(receipt=sha(receipt),switch=actual_guard.switch,monitor=actual_guard.monitor,
                               observation=actual_guard.check_observation))
                print("Independent matched Long",cid,router['success'],
                      router['success'] if guarded is None else guarded['success'],expected['switch'],flush=True)
    write(out/'completed.json',dict(lock=identity,task=task,job=allocation['JobId']))


def report():
    plan = checked()
    rows = []
    for cid, cell in sorted(plan['records'].items()):
        expected = effects(cid)
        native,router,guarded = (recorded(cid,a) for a in ARMS)
        assert native and router and expected
        assert router['first'] == native['first'] and all(router['first'][k] == v for k,v in cell['witness'].items())
        assert expected['router_digest'] == sha(Path(router['receipt']))
        assert (expected['switch'] is None) == (guarded is None)
        if guarded:
            verify_pair(router,guarded,expected)
            certificate(guarded,expected)
        if router['choice'] == 'native':
            assert native['assets']['actions.npy'] == router['assets']['actions.npy']
        case = cell['case']
        rows.append(dict(case=cid,task=case['task_index'],category=case['category'],switch=expected['switch'],
                         native=int(native['success']),router=int(router['success']),
                         guarded=int((guarded or router)['success']),
                         receipts={a:r['receipt'] for a,r in zip(ARMS,(native,router,guarded),strict=True) if r}))
    counts = Counter(r['category'] for r in rows)
    assert dict(counts) == plan['by_category'] and len(rows) == 159
    labels = {g:[r for r in rows if r['category'] == g] for g in counts}
    labels['OOD seven'] = [r for r in rows if r['category'] != 'Clean']
    labels['OOD visual and physical'] = [r for r in labels['OOD seven'] if r['category'] != 'Language Instructions']
    metrics = {}
    draws = np.random.default_rng(61207).integers(10,size=(20_000,10))
    for name, subset in labels.items():
        diff = lambda r: r['guarded']-r['router']
        wins,losses = sum(diff(r)>0 for r in subset),sum(diff(r)<0 for r in subset)
        metrics[name] = dict(cases=len(subset),successes={a:sum(r[a] for r in subset) for a in ARMS},
                             wins=wins,losses=losses,delta_pp=100*(wins-losses)/len(subset),
                             task_cluster_interval=bounds(clustered_rate(subset,diff,draws)),
                             versus_native_pp=100*np.mean([r['guarded']-r['native'] for r in subset]),
                             versus_native_interval=bounds(clustered_rate(subset,lambda r:r['guarded']-r['native'],draws)))
        if name.startswith('OOD'):
            metrics[name]['gap_to_clean'] = {
                a:dict(points=100*(np.mean([r[a] for r in labels['Clean']])-np.mean([r[a] for r in subset])),
                       interval=bounds(clustered_rate(labels['Clean'],lambda r:r[a],draws)
                                       -clustered_rate(subset,lambda r:r[a],draws))) for a in ARMS}
    table = HERE/'paired.csv'
    with table.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['case','task','category','switch',*ARMS],extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    practical = dict(gain_at_least_10=metrics['OOD seven']['versus_native_pp'] >= 10,
                     gap_at_most_10=metrics['OOD seven']['gap_to_clean']['guarded']['points'] <= 10 + 1e-8,
                     clean_decline_at_most_5=metrics['Clean']['versus_native_pp'] >= -5)
    write(HERE/'verified.json',dict(lock=sha(LOCK),metrics=metrics,rows=rows,plus_training_inputs=0,
                                   practical=practical,
                                   candidate_direct_rollouts=sum(r['switch'] is not None for r in rows),
                                   unchanged_candidates_reused=sum(r['switch'] is None for r in rows),csv=sha(table)))
    print('Independent first-grasp comparison',metrics,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','smoke','run','report'))
    parser.add_argument('--physical',type=Path)
    parser.add_argument('--task',type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.physical.resolve())
    elif args.mode == 'smoke':
        smoke()
    elif args.mode == 'run':
        run(args.task)
    else:
        report()
