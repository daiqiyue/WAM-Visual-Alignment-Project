"""Run the frozen camera rule and its three controls on separately reserved starts."""

from argparse import ArgumentParser
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from PIL import Image
import torch

from research_week_20261204.clean_appearance_router import expanded_panel as runner
from research_week_20261204.clean_appearance_router.analyze import compare
from research_week_20261204.clean_appearance_router.appearance import evaluate, pack
from research_week_20261204.clean_appearance_router.expanded_transport import TransportPolicy
from research_week_20261204.clean_appearance_router.fresh_panel_plan import checked_lock
from .development_probe import FROZEN
from .qualify import HERE, read, sha, write
from .qualify_camera_panel import CANDIDATES
from .score import scene_score, view_evidence


LOCK = HERE / 'camera_closedloop_lock.json'
RUNS = HERE / 'camera_closedloop_runs'
ARMS = ('native', 'retrieval', 'router', 'geometry_gate')


def reset_cases(receipt):
    result = read(receipt)
    assert result['all_qualified'] and result['case_count'] == 60
    assert result['counts'] == dict(exact_reset=60, same_clean_physics=60, camera_settings_changed=40)
    assert result['candidate_manifest'] == sha(CANDIDATES)
    assert result['policy_rollouts'] == result['optimizer_updates'] == 0
    journal = receipt.with_name('resets.jsonl')
    assert sha(journal) == result['raw_receipt']
    reserved = read(CANDIDATES)
    assert reserved['policy_scores_used_for_selection'] == reserved['model_training_inputs'] == reserved['policy_rollouts'] == 0
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    cases, witnesses = {}, {}
    expected = reserved['clean'] + reserved['camera']
    assert [row['case'] for row in rows] == [case['case_id'] for case in expected]
    for row, candidate in zip(rows, expected, strict=True):
        spec, first = row['case_spec'], row['first']
        assert row['repeated_exact'] and row['same_clean_physics'] and not first['goal_before_policy']
        assert row['changed_camera'] == (row['category'] == 'Camera Viewpoints')
        assert all(spec[key] == value for key, value in candidate.items())
        cases[row['case']] = dict(spec, CPU_warm_physics_sha256=first['post_warmup_simulator_state_sha256'])
        witnesses[row['case']] = first
    return cases, witnesses


def freeze(receipt):
    cases, _ = reset_cases(receipt)
    rule = read(FROZEN)
    assert all(sha(Path(path)) == digest for path, digest in rule['sources'].items())
    fit = read(Path(rule['clean_fit']))
    assert fit['metrics']['passed_clean_screen'] and fit['metrics']['threshold'] == rule['threshold']
    plan = checked_lock()
    smoke = [next(case for case, meta in cases.items() if meta['category'] == category)
             for category in ('Clean', 'Camera Viewpoints')]
    shards = [smoke] + [[case for case, spec in cases.items() if spec['task_index'] // 2 == slot and case not in smoke]
                        for slot in range(5)]
    assert len({case for group in shards for case in group}) == sum(map(len, shards)) == 60
    sources = (Path(__file__), HERE / 'CAMERA_CLOSEDLOOP.sbatch', HERE / 'closedloop_protocol.md', HERE / 'score.py',
               CANDIDATES, FROZEN, receipt, receipt.with_name('resets.jsonl'), runner.LOCK, Path(runner.__file__),
               Path(plan['weights']), Path(plan['ranking_models']), Path(plan['camera_calibration']),
               Path(plan['instruction_map']), Path(rule['clean_fit']))
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, reset=str(receipt), shards=shards,
                     checkpoint=plan['checkpoint'], arms=list(ARMS), threshold=rule['threshold'],
                     score_budget=240, warmup_steps=10, seed=7, step_limit=520, policy_updates=0))
    print('Locked fresh camera comparison', sha(LOCK), [len(group) for group in shards], flush=True)


class GeometryPolicy(TransportPolicy):
    def reset(self):
        self.geometry_decision = None
        return super().reset()

    def action(self, current, seed):
        if self.calls or self.arm_under_test != 'geometry_gate':
            return super().action(current, seed)
        instruction = current.instruction
        task = str(self.names[instruction])
        images = current.image, current.wrist_image
        appearance = evaluate(images, self.params[task])
        original = 'retrieval' if appearance > self.threshold else 'native'
        score = None
        if original == 'retrieval':
            views = [np.asarray(Image.fromarray(image).resize((128, 128), Image.Resampling.BOX)) for image in images]
            obs = runner.old.CurrentObservation(*views, current.proprio, instruction)
            grid = (runner.old.teacher_grid(self.ext.teacher, obs, self.ext.dino_proj) @ self.ext.dino_out)
            grid = grid.reshape(2, 14, 14, 32).cpu().numpy()
            score, _ = scene_score(view_evidence(grid, current.proprio, self.cal[instruction]['geometry'], self.coeff[task]))
        choice = 'native' if score is not None and score > self.geometry_threshold else original
        self.geometry_decision = dict(original=original, selected=choice, score=score, appearance_score=appearance)
        self.arm_under_test = choice
        try:
            return super().action(current, seed)
        finally:
            self.arm_under_test = 'geometry_gate'


def directory(base, arm):
    return base / ('geometry_gate/router' if arm == 'geometry_gate' else arm)


def verify_records(case, identity, threshold):
    rows = {}
    for arm in ARMS:
        matches = [directory(path, arm) / 'verified.json' for path in RUNS.glob(f"GPU_*/{case['case_id']}")]
        accepted = [path for path in matches if path.is_file()]
        if accepted:
            path, = accepted
            rows[arm] = runner.checked_arm(path, case, identity)
            assert rows[arm]['policy'] == arm
    if rows:
        assert all(record['first'] == rows['native']['first'] for record in rows.values())
    for arm in ('router', 'geometry_gate'):
        if arm not in rows:
            continue
        record = rows[arm]
        chosen = rows.get(record['choice'])
        if chosen is None:
            continue
        assert all(record[name] == chosen[name] for name in ('first_packet', 'success', 'steps', 'reason'))
        assert all(record['assets'][name] == chosen['assets'][name] for name in ('actions.npy', 'action_trace.jsonl'))
    if 'geometry_gate' in rows:
        decision = rows['geometry_gate']['geometry_decision']
        assert decision['original'] == rows['router']['choice'] and decision['appearance_score'] == rows['router']['score']
        assert decision['selected'] == rows['geometry_gate']['choice']
        assert decision['selected'] == ('native' if decision['score'] is not None and decision['score'] > threshold else decision['original'])
    return rows


def trial_group(case, witness, policy, process, pipe, base, identity, allocation):
    rows = verify_records(case, identity, policy.geometry_threshold)
    pipe.send(('qualify', case, witness))
    assert pipe.poll(180), 'Timed out waiting for repeated start'
    signal, evidence = pipe.recv()
    assert signal == 'qualified', evidence
    canonical = evidence['first']
    assert canonical == evidence['second'] and (not rows or rows['native']['first'] == canonical)
    base.mkdir(exist_ok=True)
    write(base / 'qualified_start.json', dict(evidence, witness=witness))
    policy.case = case
    policy.first_native = rows['native']['first_packet'] if rows else None
    policy.expected_start = dict(observation={key: canonical[key] for key in runner.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    order = ARMS if case['task_index'] % 2 == 0 else ('native', 'router', 'retrieval', 'geometry_gate')
    for arm in order:
        if arm in rows:
            continue
        dest = directory(base, arm)
        dest.mkdir(parents=True)
        policy.dest, policy.arm_under_test = dest, arm
        result = runner.old.run_trial(policy, process, pipe, dict(case=case, first=canonical), dest)
        packet = runner.packet_trace(dest / 'action_trace.jsonl', result['steps'])
        if arm == 'native':
            policy.first_native = packet
        write(dest / 'verified.json', dict(execution=identity, case=case['case_id'], arm=dest.name, policy=arm,
                    job=allocation['JobId'], first=canonical, first_packet=packet, choice=policy.choice,
                    score=policy.decision_score, geometry_decision=policy.geometry_decision, steps=result['steps'],
                    success=result['success'], reason=result['termination_reason'],
                    assets={name: sha(dest / name) for name in runner.ARTIFACTS}))
        print('verified', case['case_id'], arm, flush=True)
    assert set(verify_records(case, identity, policy.geometry_threshold)) == set(ARMS)


def inputs():
    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    assert lock['seed'] == 7 and lock['step_limit'] == 520 and lock['arms'] == list(ARMS)
    cases, witnesses = reset_cases(Path(lock['reset']))
    plan = checked_lock()
    assert plan['checkpoint'] == lock['checkpoint']
    return lock, sha(LOCK), cases, witnesses, plan


@contextmanager
def policy_for(plan, threshold):
    weights = read(Path(plan['weights']))
    models = read(Path(plan['ranking_models']))
    cameras = read(Path(plan['camera_calibration']))['camera_calibration']
    names = read(Path(plan['instruction_map']))['instruction_map']
    banks = {}
    for task in range(10):
        split, banks[task] = runner.old.load(task)
        assert split['names'] == [entry['name'] for entry in models[str(task)]]
    with TemporaryDirectory() as scratch:
        features = runner.old.Extractor(Path(scratch) / 'runtime')
        assert features.point['receipt']['sha256'] == plan['checkpoint']
        policy = GeometryPolicy(features, models, cameras, banks, names)
        policy.arm = 'base'
        policy.threshold = weights['threshold']
        policy.params = {key: pack(value) for key, value in weights['models'].items()}
        policy.geometry_threshold = threshold
        yield policy
        features.verify()


@torch.no_grad()
def run(slot):
    lock, identity, cases, witnesses, plan = inputs()
    allocation = runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    target = RUNS / f"GPU_{allocation['JobId']}"
    target.mkdir(parents=True)
    chosen = lock['shards'][slot]
    with (RUNS / f'shard{slot}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [case for case in chosen if len(verify_records(cases[case], identity, lock['threshold'])) < len(ARMS)]
        if pending:
            with policy_for(plan, lock['threshold']) as policy, runner.renderer(target / 'renderer', policy.ext.rt.mode) as (process, pipe):
                for case in pending:
                    base = target / case
                    try:
                        trial_group(cases[case], witnesses[case], policy, process, pipe, base, identity, allocation)
                    except Exception:
                        base.mkdir(exist_ok=True)
                        write(base / 'infrastructure_error.json', dict(case=case, detail=traceback.format_exc(), scored=False))
                        raise
    write(target / 'completed.json', dict(lock=identity, slot=slot, cases=chosen, scored_trials=len(chosen) * len(ARMS)))


def report():
    lock, identity, cases, _, _ = inputs()
    results = []
    for cid, case in cases.items():
        arms = verify_records(case, identity, lock['threshold'])
        if set(arms) == set(ARMS):
            gate = arms['geometry_gate']
            results.append(dict(case=cid, task=case['task_index'], category=case['category'],
                                **{arm: int(arms[arm]['success']) for arm in ARMS},
                                success=int(gate['success']), changed=gate['choice'] != arms['router']['choice'],
                                gate_score=gate['geometry_decision']['score']))
    print('complete paired cases', len(results), 'of', len(cases), flush=True)
    if len(results) != len(cases):
        return
    groups = {}
    for category in ('Clean', 'Camera Viewpoints'):
        subset = [row for row in results if row['category'] == category]
        groups[category] = dict(n=len(subset), successes={arm: sum(row[arm] for row in subset) for arm in ARMS},
                                changed=sum(row['changed'] for row in subset),
                                comparisons={arm: compare(subset, arm) for arm in ARMS[:-1]})
    output = HERE / 'camera_closedloop_results'
    output.mkdir(exist_ok=False)
    table = output / 'paired.csv'
    with table.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write(output / 'report.json', dict(lock=identity, cases=len(results), scored_trials=lock['score_budget'],
                                       paired_table=sha(table), groups=groups, clean_only_updates_before_test=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'report'))
    parser.add_argument('target', nargs='?')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(Path(args.target).resolve())
    elif args.command == 'run':
        run(int(args.target))
    else:
        report()
