"""Run four frozen policy conditions on each newly qualified official start."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
from pathlib import Path
import traceback
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate import camera_closedloop as camera
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import certified_replica_renderer, expanded_panel as runner
from research_week_20261204.clean_appearance_router import replica_training
from research_week_20261204.local_grasp_likelihood import run as localizer
from research_week_20261204.scene_visual import vision
from research_week_20261204.spatial_camera_registration import broad, control, matching, screen

from .qualify import checked_reservation
from .reserve import ARMS, CATEGORIES, HERE, RESERVATION


LOCK = HERE / 'execution.json'
RUNS = HERE / 'runs'
SHARDS = 7


def freeze(qualifications):
    assert not LOCK.exists() and not RUNS.exists()
    reserved = checked_reservation()
    source = read(broad.LOCK)
    assert all(sha(Path(path)) == digest for path, digest in source['sources'].items())
    plan = runner.checked_lock()
    assert source['candidate'] == 'scene_only' and source['base_actor'] == 'appearance_router'
    assert source['checkpoint'] == plan['checkpoint']
    historical = read(broad.HERE / 'broad_result.json')
    assert historical['lock'] == sha(broad.LOCK)
    assets = HERE / 'scene_assets_verified.json'
    asset_plan = HERE / 'scene_download_plan.json'
    asset_summary = read(assets)
    assert asset_summary['reservation'] == sha(RESERVATION) and asset_summary['plan'] == sha(asset_plan)
    records, covered = {}, set()
    for path in qualifications:
        result = read(path)
        assert result['reservation'] == sha(RESERVATION) and result['passed']
        assert result['scene_assets'] == sha(assets)
        assert result['policy_rollouts'] == result['plus_training_inputs'] == 0
        assert result['slot'] not in covered
        covered.add(result['slot'])
        for key, record in result['starts'].items():
            case, rank = record['case'], record['rank']
            anchor, category = key.split('|')
            expected = reserved['anchors'][anchor] if category == 'Clean' else reserved['alternatives'][key][rank]
            assert case == expected and case['category'] == category and record['witness']['goal_before_policy'] is False
            cid = case['case_id']
            assert cid not in records and case['task_index'] % 2 == result['slot']
            records[cid] = dict(cell=key, rank=rank, witness=record['witness'],
                                case=dict(case, CPU_warm_physics_sha256=record['witness']['post_warmup_simulator_state_sha256']))
    assert covered == {0, 1} and len(records) == 140
    assert Counter((r['case']['task_index'], r['case']['category']) for r in records.values()) == {
        (task, category): 2 for task in range(10) for category in CATEGORIES
    }
    assert not set(records) & {row['case'] for row in historical['rows']}
    checkpoints = {'0': dict(digest=plan['checkpoint'])}
    sources = [Path(__file__), HERE / 'EVALUATE.sbatch', HERE / 'qualify.py', HERE / 'protocol.md',
               HERE / 'report.py', HERE / 'REPORT.sbatch', asset_plan,
               RESERVATION, broad.LOCK, broad.HERE / 'broad_result.json', control.LOCK, screen.LOCK,
               Path(runner.__file__), Path(camera.__file__), Path(screen.__file__), Path(matching.__file__),
               certified_replica_renderer.CERTIFICATE, Path(certified_replica_renderer.__file__), assets, *qualifications]
    for order in replica_training.SEEDS:
        base = replica_training.OUTPUT / f'order_{order}'
        endpoint = base / 'exported_endpoint.json'
        report, = base.glob('*/completed.json')
        exported, report_data = read(endpoint), read(report)
        point = exported['point']
        assert exported['seed'] == report_data['seed'] == order and exported['training'] == sha(report)
        assert report_data['clean_only'] and report_data['new_rollouts'] == 0
        assert point['step'] == replica_training.END
        assert point['exact_parameter_optimizer_rng_roundtrip'] and point['physical_action_roundtrip']
        assert point['receipt']['sha256'] == report_data['point']['receipt']['sha256'] == sha(Path(point['receipt']['path']))
        checkpoints[str(order)] = dict(digest=point['receipt']['sha256'], point=point)
        sources.extend((endpoint, report))
    by_category = {category: sorted(cid for cid, row in records.items() if row['case']['category'] == category)
                   for category in CATEGORIES}
    slots = [[] for _ in range(SHARDS)]
    for offset, category in enumerate(CATEGORIES):
        for number, cid in enumerate(by_category[category]):
            slots[(offset + number) % SHARDS].append(cid)
    assert [len(slot) for slot in slots] == [20] * SHARDS
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, checkpoints=checkpoints,
                     records=records, slots=slots, arms=list(ARMS), categories=list(CATEGORIES),
                     warmup_steps=10, seed=7, step_limit=520, plus_training_inputs=0,
                     score_budget=len(records) * len(ARMS) * len(checkpoints)))
    print('Frozen independent panel', sha(LOCK), len(records), 'cases across', len(checkpoints), 'orders', flush=True)


def inputs():
    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    assert lock['arms'] == list(ARMS) and lock['seed'] == 7 and lock['step_limit'] == 520
    return lock, sha(LOCK)


def condition_dir(base, arm):
    return base / ('registered/router' if arm == 'registered' else arm)


def checked_group(order_root, case, identity, order, checkpoint):
    records = {}
    for arm in ARMS:
        matches = [condition_dir(base, arm) / 'verified.json'
                   for base in order_root.glob(f"GPU_*/{case['case_id']}")]
        paths = [path for path in matches if path.is_file()]
        if paths:
            path, = paths
            records[arm] = runner.checked_arm(path, case, identity)
            record = records[arm]
            assert (record['condition'], record['order'], record['checkpoint']) == (arm, order, checkpoint)
    if not records:
        return records
    native = records['native']
    assert all(record['first'] == native['first'] for record in records.values())
    if 'router' in records and records['router']['choice'] in records:
        router = records['router']
        assert_same_trajectory(router, records[router['choice']])
    if 'registered' in records:
        registered = records['registered']
        router = records['router']
        assert router['choice'] == registered['choice'] and router['score'] == registered['score']
        if not registered['registration']['applied']:
            assert_same_trajectory(registered, router)
    return records


def assert_same_trajectory(a, b):
    assert all(a[key] == b[key] for key in ('first_packet', 'steps', 'success', 'reason'))
    assert all(a['assets'][key] == b['assets'][key] for key in ('actions.npy', 'action_trace.jsonl'))


@contextmanager
def live_policy(checkpoint, plan):
    plan = dict(plan, checkpoint=checkpoint['digest'])
    base = runner.old.Extractor
    point = checkpoint.get('point')
    with ExitStack() as stack:
        if point is not None:
            class ReplicaExtractor(base):
                def __init__(self, directory):
                    replacement = dict(point=dict(point, fingerprint=point['checkpoint_fingerprint']),
                                       checkpoint_plan=str(replica_training.PLAN))
                    with patch.object(localizer.probe, 'checked', return_value=replacement):
                        super().__init__(directory)

            stack.enter_context(patch.object(runner.old, 'Extractor', ReplicaExtractor))
        policy = stack.enter_context(camera.policy_for(plan, camera.read(camera.LOCK)['threshold']))
        yield policy


class Registration:
    def __init__(self, policy):
        self.policy = policy
        self.bank = {}
        self.model = screen.Registration(policy.ext.teacher)
        self.bank_path = Path(read(control.LOCK)['bank'])
        self.teacher_grid = runner.old.teacher_grid
        self.project = vision.project
        self.matrix = matching.IDENTITY
        self.evidence = None

    def capture(self, model, current, projection):
        assert model is self.model.model and self.evidence is None
        task = str(self.policy.names[current.instruction])
        if task not in self.bank:
            self.bank[task] = screen.read_bank(self.bank_path, task)
        fits, evidence = self.model.estimate(current.image, current.wrist_image, current.proprio,
                  self.policy.cal[current.instruction]['geometry'], self.bank[task], modes=('scene_only',))
        self.matrix, status = fits['scene_only']
        self.evidence = dict(evidence, **status, matrix=self.matrix.tolist())
        return self.teacher_grid(model, current, projection)

    def coords(self, points, pose, calibration, view):
        uv, seen = self.project(points, pose, calibration, view)
        return matching.coordinates(uv, seen, view, self.matrix)

    @contextmanager
    def enabled(self):
        self.matrix, self.evidence = matching.IDENTITY, None
        with patch.object(runner.old, 'teacher_grid', self.capture), patch.object(vision, 'project', self.coords):
            yield

    def diagnostic(self, choice):
        if choice == 'native':
            assert self.evidence is None
            return dict(applied=False, reason='native_route', matrix=matching.IDENTITY.tolist())
        assert self.evidence is not None
        return self.evidence


def trial_group(case, witness, policy, registration, renderer, output, identity, order, checkpoint, allocation, previous):
    process, pipe = renderer
    pipe.send(('qualify', case, witness))
    assert pipe.poll(180), 'Two live pre-action resets timed out'
    signal, evidence = pipe.recv()
    assert signal == 'qualified', evidence
    canonical = evidence['first']
    assert canonical == evidence['second'] and (not previous or canonical == previous['native']['first'])
    write(output / 'qualified_start.json', dict(evidence, witness=witness))
    policy.case = case
    policy.expected_start = dict(observation={key: canonical[key] for key in runner.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    policy.first_native = previous['native']['first_packet'] if previous else None
    conditions = ARMS if case['task_index'] % 2 == 0 else ('native', 'router', 'retrieval', 'registered')
    for arm in conditions:
        if arm in previous:
            continue
        dest = condition_dir(output, arm)
        dest.mkdir(parents=True)
        policy.dest, policy.arm_under_test = dest, dest.name
        with ExitStack() as stack:
            if arm == 'registered':
                stack.enter_context(registration.enabled())
            result = runner.old.run_trial(policy, process, pipe, dict(case=case, first=canonical), dest)
        packet = runner.packet_trace(dest / 'action_trace.jsonl', result['steps'])
        if arm == 'native':
            policy.first_native = packet
        diagnostic = registration.diagnostic(policy.choice) if arm == 'registered' else None
        write(dest / 'verified.json', dict(execution=identity, case=case['case_id'], arm=dest.name,
                    condition=arm, order=order, checkpoint=checkpoint, job=allocation['JobId'], first=canonical,
                    first_packet=packet, choice=policy.choice, score=policy.decision_score, registration=diagnostic,
                    steps=result['steps'], success=result['success'], reason=result['termination_reason'],
                    assets={name: sha(dest / name) for name in runner.ARTIFACTS}))
        print('verified independent', order, case['case_id'], case['category'], arm, result['success'], flush=True)


def run(order, slot):
    import torch

    lock, identity = inputs()
    allocation = runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    order_root = RUNS / f'order_{order}'
    order_root.mkdir(parents=True, exist_ok=True)
    selected = lock['slots'][slot]
    checkpoint = lock['checkpoints'][str(order)]
    plan = runner.checked_lock()
    receipt = certified_replica_renderer.CERTIFICATE
    worker = partial(certified_replica_renderer.worker, certificate=str(receipt), digest=lock['sources'][str(receipt)])
    output = order_root / f"GPU_{allocation['JobId']}"
    with (order_root / f'slot_{slot}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir()
        failures = []
        with torch.no_grad(), live_policy(checkpoint, plan) as policy, patch.object(runner, 'render_worker', worker):
            registration = Registration(policy)
            session = ExitStack()
            try:
                renderer = None
                for cid in selected:
                    meta = lock['records'][cid]
                    case, witness = meta['case'], meta['witness']
                    previous = checked_group(order_root, case, identity, order, checkpoint['digest'])
                    if len(previous) == len(ARMS):
                        continue
                    home = output / cid
                    home.mkdir()
                    try:
                        if renderer is None:
                            renderer = session.enter_context(runner.renderer(output / f'renderer_{len(failures)}', policy.ext.rt.mode))
                        trial_group(case, witness, policy, registration, renderer, home, identity,
                                    order, checkpoint['digest'], allocation, previous)
                        assert len(checked_group(order_root, case, identity, order, checkpoint['digest'])) == len(ARMS)
                    except Exception:
                        failures.append(cid)
                        write(home / 'infrastructure_error.json', dict(case=cid, scored=False, error=traceback.format_exc()))
                        print('infrastructure error', cid, flush=True)
                        session.close()
                        renderer = None
            finally:
                session.close()
        write(output / 'completed.json', dict(lock=identity, job=allocation['JobId'], order=order, slot=slot,
                                              cases=selected, failures=failures))
        assert not failures, failures


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest='verb', required=True)
    freezing = verbs.add_parser('freeze')
    freezing.add_argument('receipts', nargs=2, type=Path)
    running = verbs.add_parser('run')
    running.add_argument('order', type=int, choices=(0, 1, 2))
    running.add_argument('slot', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.verb == 'freeze':
        freeze(args.receipts)
    else:
        run(args.order, args.slot)
