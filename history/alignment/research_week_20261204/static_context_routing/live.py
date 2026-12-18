"""Evaluate the clean static context rule on all fixed order-zero Long starts."""

from argparse import ArgumentParser
import fcntl
from functools import partial
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import certified_replica_renderer as certified
from research_week_20261204.clean_appearance_router import expanded_panel as renderer
from research_week_20261204.clean_appearance_router.appearance import evaluate
from research_week_20261204.clean_appearance_router.expanded_transport import TransportPolicy
from research_week_20261204.independent_registration import run as baseline

from .fit import HERE, METHODS, PLAN, appearance, pack, score


LOCK = HERE / 'development_execution.json'
RUNS = HERE / 'live'
SHARDS = 2


def route(original, context, threshold):
    assert original in ('native', 'retrieval')
    return original if context > threshold else 'native'


def freeze():
    old_lock, identity = baseline.inputs()
    result = baseline.HERE / 'results_0/verified.json'
    report = read(result)
    assert report['lock'] == identity and report['scored_rollouts'] == 560 and report['plus_training_inputs'] == 0
    cases = sorted(old_lock['records'],
                   key=lambda i: (old_lock['records'][i]['case']['task_index'],
                                  old_lock['records'][i]['case']['category'], i))
    assert set(cases) == {r['case'] for r in report['rows']} and len(cases) == 140
    sources = [Path(__file__), HERE / 'protocol.md', HERE / 'LIVE.sbatch', PLAN, result,
               Path(baseline.__file__), certified.CERTIFICATE]
    write(LOCK, dict(parent=identity, clean_fit=sha(PLAN), plus_training_inputs=0, order=0,
                     sources={str(p): sha(p) for p in sources}, cases=cases,
                     shards=[cases[i::SHARDS] for i in range(SHARDS)]))
    print('Frozen all', len(cases), 'previous order-zero development starts', sha(LOCK), flush=True)


class ContextPolicy(TransportPolicy):
    def reset(self):
        self.context_trace = None
        return super().reset()

    def action(self, current, seed):
        if self.calls:
            return super().action(current, seed)
        task = str(self.names[current.instruction])
        original_value = evaluate((current.image, current.wrist_image), self.params[task])
        original = 'retrieval' if original_value > self.threshold else 'native'
        outside = appearance(current.image)
        raw = {m: score(outside, self.context_weights[m][task]) for m in METHODS}
        choices = {m: route(original, raw[m], self.context_thresholds[m]) for m in METHODS}
        self.context_trace = dict(original=original, original_score=original_value, scores=raw, choices=choices)
        self.arm_under_test = choices['static']
        try:
            return super().action(current, seed)
        finally:
            self.arm_under_test = 'router'


def existing(case, identity):
    items = list(RUNS.glob(f"GPU_*/{case['case_id']}/router/verified.json"))
    if not items:
        return None
    path, = items
    row = renderer.checked_arm(path, case, identity)
    assert row['method'] == 'static'
    return row


def trial_group(case, meta, previous, policy, process, pipe, output, fit_job):
    cid = case['case_id']
    pipe.send(('qualify', case, meta['witness']))
    assert pipe.poll(180), cid
    signal, evidence = pipe.recv()
    assert signal == 'qualified', evidence
    canonical = evidence['first']
    assert canonical == evidence['second'] == previous['router']['first']
    dest = output / cid / 'router'
    dest.mkdir(parents=True)
    policy.case, policy.dest, policy.arm_under_test = case, dest, 'router'
    policy.expected_start = dict(observation={key: canonical[key] for key in renderer.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    policy.first_native = previous['native']['first_packet']
    result = renderer.old.run_trial(policy, process, pipe, dict(case=case, first=canonical), dest)
    decision = policy.context_trace
    assert decision['original'] == previous['router']['choice'] and decision['original_score'] == previous['router']['score']
    assert decision['choices']['static'] == policy.choice
    expected = previous[policy.choice]
    trace = renderer.packet_trace(dest / 'action_trace.jsonl', result['steps'])
    assert trace == expected['first_packet']
    assert (result['success'], result['steps'], result['termination_reason']) == (
        expected['success'], expected['steps'], expected['reason'])
    files = {name: sha(dest / name) for name in renderer.ARTIFACTS}
    assert all(files[name] == expected['assets'][name] for name in ('actions.npy', 'action_trace.jsonl'))
    write(dest / 'verified.json', dict(execution=sha(LOCK), case=cid, arm='router', method='static',
          first=canonical, choice=policy.choice, success=result['success'], steps=result['steps'],
          reason=result['termination_reason'], first_packet=trace, assets=files,
          original_success=previous['router']['success'], native_success=previous['native']['success'],
          uniform_success=previous[decision['choices']['uniform']]['success'],
          uniform_reference=previous[decision['choices']['uniform']]['receipt'], decision=decision, fit_job=fit_job))
    return existing(case, sha(LOCK))


def run(fit_job, slot):
    import torch

    protocol = read(LOCK)
    assert protocol['plus_training_inputs'] == protocol['order'] == 0
    assert all(sha(Path(p)) == h for p,h in protocol['sources'].items())
    old_lock, old_identity = baseline.inputs()
    assert protocol['parent'] == old_identity
    fit_dir = HERE / f'GPU_{fit_job}'
    proof = read(fit_dir / 'verified.json')
    model = read(fit_dir / 'weights.json')
    assert proof['lock'] == protocol['clean_fit'] == sha(PLAN) and proof['plus_training_inputs'] == 0
    assert proof['weights'] == sha(fit_dir / 'weights.json')
    context_weights = {m: {task: pack(x) for task,x in model['models'][m].items()} for m in METHODS}
    baseline_plan = renderer.checked_lock()
    point = old_lock['checkpoints']['0']
    certificate = certified.CERTIFICATE
    certified_worker = partial(certified.worker, certificate=str(certificate),
                               digest=old_lock['sources'][str(certificate)])
    allocation = renderer.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    RUNS.mkdir(exist_ok=True)
    output = RUNS / f"GPU_{allocation['JobId']}"
    output.mkdir()
    with (RUNS / f'slot_{slot}.lock').open('a') as guard, torch.no_grad():
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metas = {cid: old_lock['records'][cid] for cid in protocol['shards'][slot]}
        todo = [c for c in metas if existing(metas[c]['case'], sha(LOCK)) is None]
        if todo:
            with baseline.live_policy(point, baseline_plan) as base, patch.object(renderer, 'render_worker', certified_worker):
                policy = ContextPolicy(base.ext, base.coeff, base.cal, base.bank, base.names)
                policy.arm = 'base'
                policy.params, policy.threshold = base.params, base.threshold
                policy.context_weights, policy.context_thresholds = context_weights, model['thresholds']
                with renderer.renderer(output / 'renderer', policy.ext.rt.mode) as (process, pipe):
                    for cid in todo:
                        meta = metas[cid]
                        case = meta['case']
                        previous = baseline.checked_group(baseline.RUNS / 'order_0', case, old_identity, 0, point['digest'])
                        assert set(previous) == set(old_lock['arms'])
                        row = trial_group(case, meta, previous, policy, process, pipe, output, fit_job)
                        assert row
                        print('verified live', cid, row['choice'], row['original_success'], row['success'], flush=True)
        rows = {cid: existing(meta['case'], sha(LOCK)) for cid,meta in metas.items()}
        assert all(row and row['fit_job'] == fit_job for row in rows.values())
        write(output / 'verified.json', dict(lock=sha(LOCK), slot=slot, model=fit_job,
                                            proofs={cid: row['receipt'] for cid,row in rows.items()}, verified_rollouts=len(rows)))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze','run'))
    cli.add_argument('fit_job', nargs='?', type=int)
    cli.add_argument('slot', nargs='?', type=int, choices=range(SHARDS))
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    else:
        run(args.fit_job, args.slot)
