"""Run the paired clean control comparison for a qualified wrist readout."""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path

import torch

from .. import camera_closedloop as camera
from ..qualify import read, sha, write
from . import distillation, width
from .retrieval_adapter import for_retrieval
from .wide_retrieval import WideWristPolicy, project_readout


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'wrist_clean_control_lock.json'
RUNS = HERE / 'wrist_clean_control_runs'
ARMS = ('wrist', 'candidate_wrist')


def freeze(fit):
    proof = fit / 'verified.json'
    manifest = read(proof)
    assert manifest['plus_inputs'] == 0
    if manifest['lock'] == sha(distillation.LOCK):
        assert manifest['clean_screen_passed']
        method = dict(kind='distillation', readout='distilled_wrist')
        method_lock = distillation.LOCK
    else:
        assert manifest['lock'] == sha(width.LOCK) and manifest['selected_width'] in (64, 768)
        method = dict(kind='width', readout=str(manifest['selected_width']), width=manifest['selected_width'])
        method_lock = width.LOCK
    distillation.verify_manifest(manifest)
    control_model = distillation.CONTROL / 'models.json'
    control_proof = read(distillation.CONTROL / 'verified.json')
    assert control_proof['sources'][str(control_model)] == sha(control_model)
    baseline, identity, cases, _, _ = camera.inputs()
    clean = sorted((key for key, case in cases.items() if case['category'] == 'Clean'),
                   key=lambda key: (cases[key]['task_index'], cases[key]['init_state_id']))
    assert len(clean) == 20
    smoke = [next(key for key in clean if cases[key]['task_index'] == task) for task in (0, 1)]
    remaining = [key for key in clean if key not in smoke]
    references = {}
    sources = (Path(__file__), HERE / 'clean_control_protocol.md', HERE / 'CLEAN_CONTROL.sbatch',
               HERE / 'retrieval_adapter.py', HERE / 'wide_retrieval.py', proof, fit / 'models.json', camera.LOCK,
               method_lock, control_model)
    for key in clean:
        arms = camera.verify_records(cases[key], identity, baseline['threshold'])
        references[key] = {arm: {'receipt': arms[arm]['receipt'], 'sha256': sha(Path(arms[arm]['receipt']))}
                           for arm in ('native', 'retrieval')}
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, fit=str(fit), method=method, references=references,
                     shards=[smoke, remaining[:9], remaining[9:]], seed=7, step_limit=520,
                     allowed_net_clean_losses=1, plus_inputs=0, planned_new_rollouts=40))


def inputs():
    lock = read(LOCK)
    distillation.verify_manifest(lock)
    baseline, identity, cases, witnesses, plan = camera.inputs()
    assert lock['seed'] == baseline['seed'] and lock['step_limit'] == baseline['step_limit'] and lock['plus_inputs'] == 0
    keys = [key for selection in lock['shards'] for key in selection]
    assert len(keys) == len(set(keys)) == 20 and set(keys) == set(lock['references'])
    refs = {}
    for key, actors in lock['references'].items():
        assert cases[key]['category'] == 'Clean'
        refs[key] = {}
        for arm, expected in actors.items():
            receipt = Path(expected['receipt'])
            assert sha(receipt) == expected['sha256']
            refs[key][arm] = camera.runner.checked_arm(receipt, cases[key], identity)
        assert refs[key]['native']['first'] == refs[key]['retrieval']['first']
    fitted = read(Path(lock['fit']) / 'models.json')
    direct = read(distillation.CONTROL / 'models.json')
    coefficients = {'wrist': {task: for_retrieval(rows) for task, rows in direct.items()}}
    method = lock['method']
    projections = None
    if method['kind'] == 'width':
        adapted = {task: project_readout(rows, method['width']) for task, rows in fitted.items()}
        coefficients['candidate_wrist'] = {task: result[0] for task, result in adapted.items()}
        projections = {task: result[1] for task, result in adapted.items()}
    else:
        coefficients['candidate_wrist'] = {task: for_retrieval([row if row['fixed'] else dict(row, wrist=row['distilled_wrist'])
                                                                for row in rows]) for task, rows in fitted.items()}
    return lock, sha(LOCK), baseline, cases, witnesses, plan, refs, coefficients, projections


def checked_result(path, case, identity, actor, original):
    row = camera.runner.checked_arm(path, case, identity)
    trace = path.with_name('controller_trace.json')
    assert row['variant'] == actor and row['first'] == original['first'] and row['controller_trace'] == sha(trace)
    controller = read(trace)
    packets = [json.loads(line) for line in path.with_name('action_trace.jsonl').read_text().splitlines()]
    assert [entry['sha'] for entry in controller] == [entry['action_sha256'] for entry in packets]
    assert all(entry['k'] == index * 8 and 0 <= entry['skill_commands'] <= 8 for index, entry in enumerate(controller))
    demonstration_steps = sum(min(step['skill_commands'], row['steps'] - step['k']) for step in controller)
    return dict(success=int(row['success']), steps=row['steps'], native_steps=row['steps'] - demonstration_steps,
                receipt=str(path), receipt_sha256=sha(path))


def existing_result(key, case, identity, actor, original):
    matches = list(RUNS.glob(f'GPU_*/{key}/{actor}/retrieval/verified.json'))
    if matches:
        receipt, = matches
        return checked_result(receipt, case, identity, actor, original)


@torch.no_grad()
def run(slot):
    lock, identity, baseline, cases, witnesses, plan, refs, coefficients, projections = inputs()
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    selected = lock['shards'][slot]
    root = RUNS / f"GPU_{allocation['JobId']}"
    root.mkdir(parents=True)
    completed, new_rollouts = [], 0
    with (RUNS / f'shard_{slot}.lock').open('a') as guard, camera.policy_for(plan, baseline['threshold']) as base_policy:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate = (base_policy if projections is None else WideWristPolicy(
            base_policy, lock['method']['width'], coefficients['candidate_wrist'], projections))
        policies = dict(wrist=base_policy, candidate_wrist=candidate)
        with camera.runner.renderer(root / 'renderer', base_policy.ext.rt.mode) as (process, pipe):
            for key in selected:
                case, witness = cases[key], witnesses[key]
                original = refs[key]['native']
                order = ARMS if case['task_index'] % 2 == 0 else tuple(reversed(ARMS))
                missing = [actor for actor in order if existing_result(key, case, identity, actor, original) is None]
                if not missing:
                    completed.append(key)
                    continue
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Timed out checking the two pre-action resets'
                signal, evidence = pipe.recv()
                assert signal == 'qualified', evidence
                canonical = evidence['first']
                assert canonical == evidence['second'] == original['first'], 'Clean development observation differs from archived control'
                base = root / key
                base.mkdir()
                write(base / 'qualified_start.json', evidence)
                for actor in missing:
                    policy = policies[actor]
                    policy.case, policy.first_native = case, original['first_packet']
                    policy.expected_start = dict(observation={name: canonical[name] for name in camera.runner.OBSERVATION},
                                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                    destination = base / actor / 'retrieval'
                    destination.mkdir(parents=True)
                    policy.dest, policy.arm_under_test, policy.coeff = destination, 'retrieval', coefficients[actor]
                    result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=canonical), destination)
                    trace = destination / 'controller_trace.json'
                    write(trace, policy.trace)
                    receipt = destination / 'verified.json'
                    write(receipt, dict(execution=identity, case=key, arm='retrieval', variant=actor,
                                        job=allocation['JobId'], first=canonical,
                                        first_packet=camera.runner.packet_trace(destination / 'action_trace.jsonl', result['steps']),
                                        choice=policy.choice, success=result['success'], steps=result['steps'],
                                        reason=result['termination_reason'], controller_trace=sha(trace),
                                        assets={name: sha(destination / name) for name in camera.runner.ARTIFACTS}))
                    checked_result(receipt, case, identity, actor, original)
                    new_rollouts += 1
                    print('verified clean readout rollout', key, actor, flush=True)
                completed.append(key)
    write(root / 'completed.json', dict(execution=identity, slot=slot, cases=completed, new_rollouts=new_rollouts))


def report():
    lock, identity, _, cases, _, _, refs, _, _ = inputs()
    rows = []
    for key, actors in refs.items():
        values = {arm: existing_result(key, cases[key], identity, arm, actors['native']) for arm in ARMS}
        if all(result is not None for result in values.values()):
            rows.append(dict(case=key, joint=int(actors['retrieval']['success']), **values))
    assert len(rows) == len(refs) == 20
    counts = {arm: sum(row[arm]['success'] for row in rows) for arm in ARMS}
    counts['joint'] = sum(row['joint'] for row in rows)
    passed = counts['joint'] - counts['candidate_wrist'] <= lock['allowed_net_clean_losses']
    write(HERE / 'wrist_clean_control_results.json', dict(lock=identity, method=lock['method'], rows=rows,
          successes=counts, passed_clean_control=passed, new_rollouts=40, plus_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(Path(args.argument).resolve())
    elif args.mode == 'run':
        run(int(args.argument))
    else:
        report()
