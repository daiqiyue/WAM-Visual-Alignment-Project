"""Run a frozen strategy and its matched controls on the sealed official panel."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
from pathlib import Path
import traceback
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import certified_replica_renderer as certified
from research_week_20261204.clean_appearance_router import expanded_panel as renderer
from research_week_20261204.independent_registration import run as original
from research_week_20261204.static_context_routing.compare_completed import OUT as DEVELOPMENT
from .confirm_policy import CHOICES, GEOMETRY, NEW_CONTEXT, OLD_CONTEXT, ConfirmationPolicy, clean_weights
from .qualify_rgb import HEADLESS
from .verify_reservation import HERE, RECEIPT, SOURCE


SMOKE = HERE/'confirmation_transport_lock.json'
LOCK = HERE/'confirmation_policy_lock.json'
RGB = HERE/'rgb_GPU_7594834/verified.json'
RUNS = HERE/'confirmation_runs'
CONTROL_ARMS = ('native','router','candidate')
SHARDS = 8
DEVELOPMENT_CASES = (('clean_t02_i34','uniform','native'),('plus_long_0063_i39','two_view','native'),
                     ('clean_t02_i34','router','retrieval'))


def shared_sources():
    from . import confirm_policy
    from research_week_20261204.spatial_camera_registration import broad, control, matching, screen

    return (Path(__file__), Path(confirm_policy.__file__), HERE/'CONFIRM.sbatch', HERE/'confirmation_protocol.md',
            Path(renderer.__file__), Path(certified.__file__), certified.CERTIFICATE, Path(original.__file__),
            original.LOCK, renderer.LOCK, OLD_CONTEXT, NEW_CONTEXT, GEOMETRY, broad.LOCK, control.LOCK,
            screen.LOCK, Path(matching.__file__), Path(screen.__file__))


def freeze_smoke():
    assert not SMOKE.exists()
    source, digest = original.inputs()
    checkpoint = source['checkpoints']['0']
    holdout = {r['case_id'] for r in read(SOURCE)['cases']}
    rows = []
    for cid, method, actor in DEVELOPMENT_CASES:
        assert cid not in holdout
        case = source['records'][cid]['case']
        old = original.checked_group(original.RUNS/'order_0',case,digest,0,checkpoint['digest'])
        assert old['router']['choice'] == 'retrieval'
        rows.append(dict(case=case, witness=old['native']['first'], method=method, actor=actor,
                         expected=old[actor]['receipt'], first_native=old['native']['first_packet']))
    files = (*shared_sources(), *(Path(r['expected']) for r in rows), SOURCE)
    write(SMOKE,dict(sources={str(p):sha(p) for p in files}, rows=rows, checkpoint=checkpoint,
                     confirmation_cases=0, plus_training_inputs=0))
    print('Frozen exposed parity smoke',sha(SMOKE),flush=True)


def select(development):
    direct = ('router','scene_registered','uniform','matched_static','two_view')
    summary = development['counts']
    clean = summary['Clean']['successes']
    ood = summary['OOD']['successes']
    candidates = [m for m in CHOICES if clean[m] >= clean['router']]
    return min(candidates,key=lambda m:(-ood[m],m not in direct,CHOICES.index(m)))


def freeze_confirm(smoke_path):
    assert not LOCK.exists() and not RUNS.exists()
    smoke = read(smoke_path)
    assert smoke['lock'] == sha(SMOKE) and smoke['passed'] == len(DEVELOPMENT_CASES) and smoke['confirmation_cases'] == 0
    dev = read(DEVELOPMENT)
    assert dev['confirmation_scores_used'] == dev['plus_training_inputs'] == 0 and len(dev['rows']) == 140
    assert all(sha(Path(p)) == v for p,v in dev['sources'].items())
    selected = select(dev)
    reservation, proof, rgb = map(read,(RECEIPT,HEADLESS,RGB))
    assert reservation['reservation'] == sha(SOURCE) and reservation['scored_rollouts'] == 0
    assert proof['passed'] and rgb['passed'] == 16 and proof['scored_rollouts'] == rgb['scored_rollouts'] == 0
    headless = {r['case']:r for r in proof['checks']}
    known = {r['case']:r['signatures'][0] for r in rgb['rows']}
    cases = read(SOURCE)['cases']
    assert len(cases) == 160 and set(headless) == {c['case_id'] for c in cases}
    assert not set(headless) & {c['case'] for c in dev['rows']}
    assert all(r['seed'] == 7 for r in cases)
    records, shards = {}, [[] for _ in range(SHARDS)]
    categories = sorted({r['category'] for r in cases})
    for offset, category in enumerate(categories):
        rows = sorted((r for r in cases if r['category']==category),key=lambda r:(r['task_index'],r['case_id']))
        assert len(rows) == 20
        for index, case in enumerate(rows):
            cid = case['case_id']
            start = headless[cid]
            witness = dict(post_warmup_simulator_state_sha256=start['physics'],robot=start['robot'],
                           noise_code=start['noise'],goal_before_policy=False)
            if cid in known:
                assert all(known[cid][k] == v for k,v in witness.items())
                witness = known[cid]
            records[cid] = dict(case=dict(case,CPU_warm_physics_sha256=start['physics']),witness=witness)
            shards[(offset+index) % SHARDS].append(cid)
    assert all(len(slot) == 20 for slot in shards)
    assert Counter(c['category'] for c in cases) == {k:20 for k in categories}
    files = (*shared_sources(), DEVELOPMENT, SOURCE, RECEIPT, RGB, HEADLESS, SMOKE, smoke_path)
    write(LOCK,dict(sources={str(p):sha(p) for p in files}, conditions=list(CONTROL_ARMS),
                    selection=dict(method=selected, rule='Maximize development OOD subject to no clean decline.'),
                    records=records, shards=shards, checkpoint=smoke['checkpoint'], plus_training_inputs=0,
                    confirmation_scores_seen_before_lock=0, step_limit=520, warmup=10, seed=7))
    print('Locked confirmation candidate',selected,sha(LOCK),flush=True)


def checked(path):
    lock = read(path)
    assert all(sha(Path(p)) == v for p,v in lock['sources'].items()) and lock['plus_training_inputs'] == 0
    return lock


@contextmanager
def live(checkpoint, output):
    import torch

    alloc = renderer.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with torch.no_grad(), original.live_policy(checkpoint,renderer.checked_lock()) as base:
        policy = ConfirmationPolicy(base.ext,base.coeff,base.cal,base.bank,base.names)
        policy.arm = 'base'
        policy.params,policy.threshold = base.params,base.threshold
        policy.context_reference,policy.geometry_threshold = clean_weights()
        worker = partial(certified.worker,certificate=str(certified.CERTIFICATE),digest=sha(certified.CERTIFICATE))
        with patch.object(renderer,'render_worker',worker):
            yield alloc,policy,original.Registration(policy)


def pre_action(pipe, case, witness):
    pipe.send(('qualify',case,witness))
    assert pipe.poll(180),'Repeated reset timed out'
    signal,evidence = pipe.recv()
    assert signal == 'qualified', evidence
    assert evidence['first'] == evidence['second']
    return evidence['first']


def condition_directory(home, arm):
    return home/'native' if arm == 'native' else home/arm/'router'


def run_arm(case, canonical, condition, method, first_native, policy, registration, process, pipe, dest, identity, checkpoint):
    dest.mkdir(parents=True)
    policy.case,policy.dest,policy.condition = case,dest,method
    policy.first_native = first_native
    policy.expected_start = dict(observation={key:canonical[key] for key in renderer.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'],raw=case['raw_float64_sha256'])
    with ExitStack() as stack:
        if method == 'scene_registered':
            stack.enter_context(registration.enabled())
        finished = renderer.old.run_trial(policy,process,pipe,dict(case=case,first=canonical),dest)
    route = policy.route_receipt
    assert route['actor'] == policy.choice
    packet = renderer.packet_trace(dest/'action_trace.jsonl',finished['steps'])
    record = dict(execution=identity,case=case['case_id'],arm=dest.name,condition=condition,method=method,
                  checkpoint=checkpoint,first=canonical,first_packet=packet,choice=policy.choice,
                  score=route['appearance'],route=route,steps=finished['steps'],success=finished['success'],
                  reason=finished['termination_reason'],seconds=finished['seconds'],
                  registration=registration.diagnostic(policy.choice) if method=='scene_registered' else None,
                  assets={name:sha(dest/name) for name in renderer.ARTIFACTS})
    write(dest/'verified.json',record)
    return renderer.checked_arm(dest/'verified.json',case,identity)


def smoke():
    import os

    lock = checked(SMOKE)
    identity = sha(SMOKE)
    out = HERE/f"confirmation_smoke_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    passed = []
    with live(lock['checkpoint'],out) as (alloc,policy,registration), renderer.renderer(out/'renderer',policy.ext.rt.mode) as (process,pipe):
        for row in lock['rows']:
            case = row['case']
            canonical = pre_action(pipe,case,row['witness'])
            receipt = run_arm(case,canonical,row['method'],row['method'],row['first_native'],policy,registration,
                              process,pipe,condition_directory(out/case['case_id'],row['method']),identity,
                              lock['checkpoint']['digest'])
            expected = read(Path(row['expected']))
            assert receipt['choice'] == row['actor']
            assert all(receipt[k] == expected[k] for k in ('first','first_packet','success','steps','reason'))
            assert all(receipt['assets'][k] == expected['assets'][k] for k in ('actions.npy','action_trace.jsonl'))
            passed.append(dict(receipt=receipt['receipt'],case=case['case_id'],method=row['method']))
            print('Exposed exact trace',case['case_id'],row['method'],flush=True)
    write(out/'verified.json',dict(lock=identity,passed=len(passed),rows=passed,confirmation_cases=0,job=alloc['JobId']))


def existing(case, identity, digest):
    rows = {}
    for arm in CONTROL_ARMS:
        paths = [condition_directory(home,arm)/'verified.json' for home in RUNS.glob(f"GPU_*/{case['case_id']}")]
        found = [p for p in paths if p.exists()]
        if found:
            path, = found
            rows[arm] = renderer.checked_arm(path,case,identity)
            assert rows[arm]['condition'] == arm and rows[arm]['checkpoint'] == digest
    if rows:
        assert all(r['first'] == rows['native']['first'] for r in rows.values())
    return rows


def run(slot):
    import os

    lock,identity = checked(LOCK),sha(LOCK)
    checkpoint = lock['checkpoint']
    methods = dict(native='native',router='router',candidate=lock['selection']['method'])
    RUNS.mkdir(exist_ok=True)
    out = RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with (RUNS/f'slot_{slot}.lock').open('a') as guard, live(checkpoint,out) as (alloc,policy,registration):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        session = ExitStack()
        connection, failures = None, []
        try:
            for cid in lock['shards'][slot]:
                meta = lock['records'][cid]
                case,witness = meta['case'],meta['witness']
                past = existing(case,identity,checkpoint['digest'])
                if len(past) == len(CONTROL_ARMS):
                    continue
                home = out/cid
                home.mkdir()
                try:
                    if connection is None:
                        connection = session.enter_context(renderer.renderer(out/f'renderer_{len(failures)}',policy.ext.rt.mode))
                    process,pipe = connection
                    canonical = pre_action(pipe,case,witness)
                    assert not past or canonical == past['native']['first']
                    for arm in CONTROL_ARMS:
                        if arm not in past:
                            first = past['native']['first_packet'] if past else None
                            past[arm] = run_arm(case,canonical,arm,methods[arm],first,policy,registration,process,pipe,
                                               condition_directory(home,arm),identity,checkpoint['digest'])
                            print('Verified confirmation',cid,arm,flush=True)
                    for arm, record in past.items():
                        if arm != 'native' and record['choice'] == 'native':
                            assert record['assets']['actions.npy'] == past['native']['assets']['actions.npy']
                except Exception:
                    failures.append(cid)
                    write(home/'infrastructure_error.json',dict(case=cid,error=traceback.format_exc(),scored=False))
                    print('Infrastructure problem',cid,flush=True)
                    session.close()
                    connection = None
        finally:
            session.close()
        write(out/'completed.json',dict(lock=identity,job=alloc['JobId'],cases=lock['shards'][slot],failures=failures))
        assert not failures,failures


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze-smoke','smoke','freeze-confirm','run'))
    cli.add_argument('arg',nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze-confirm':
        freeze_confirm(Path(args.arg).absolute())
    elif args.mode == 'run':
        run(int(args.arg))
    else:
        {'freeze-smoke':freeze_smoke,'smoke':smoke}[args.mode]()
