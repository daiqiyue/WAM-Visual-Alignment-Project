"""Run paired native, unmodified retrieval and corrected retrieval on physical starts."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .. import camera_closedloop as camera
from ..qualify import read, sha, write
from ..wrist_only.followup_control import qualified_cases
from . import screen
from .geometry import correction, fixture, nearest_template, warp_rgb


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'control_lock.json'
CLEAN = HERE / 'clean_control.json'
INDEPENDENT = HERE / 'independent_control.json'
RUNS = HERE / 'control_runs'
ARMS = ('native', 'retrieval', 'canonical')


def freeze(screen_receipt, fresh_receipt):
    measured = read(screen_receipt)
    screen.verify(measured)
    assert measured['lock'] == sha(screen.LOCK) and measured['qualifies_for_clean_policy_check']
    assert measured['plus_inputs'] == measured['new_optimizer_updates'] == measured['new_policy_rollouts'] == 0
    _, _, previous, _, plan = camera.inputs()
    assert Path(plan['ranking_models']).samefile(screen.source.FITTED / 'models.json')
    fresh_cases, _ = qualified_cases(fresh_receipt)
    clean = [key for key, case in previous.items() if case['category'] == 'Clean']
    assert len(clean) == 20
    pilot = [next(key for key in clean if previous[key]['task_index'] == task) for task in (0, 1)]
    remaining = [key for key in clean if key not in pilot]
    shards = dict(clean=[pilot, remaining[:9], remaining[9:]],
                  fresh=[[key for key, case in fresh_cases.items() if case['task_index'] // 2 == pair]
                         for pair in range(5)])
    assert [len(group) for group in shards['fresh']] == [12] * 5
    assert not set(previous) & set(fresh_cases)
    sources = (Path(__file__), HERE / 'control_protocol.md', HERE / 'CONTROL.sbatch', HERE / 'CONTROL_REPORT.sbatch',
               screen.LOCK, screen_receipt, fresh_receipt, camera.LOCK, Path(camera.__file__),
               Path(camera.runner.__file__), Path(camera.runner.old.__file__))
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, proof=str(screen_receipt),
                     fresh_reset=str(fresh_receipt), shards=shards, arms=list(ARMS), maximum_clean_net_losses=1,
                     checkpoint=plan['checkpoint'], seed=7, step_limit=520, new_optimizer_updates=0, plus_training_inputs=0))
    print('locked 20 matched clean qualifications and independent 60-case panel', sha(LOCK), flush=True)


def inputs(stage):
    lock = read(LOCK)
    screen.verify(lock)
    baseline, identity, previous, previous_witness, plan = camera.inputs()
    assert lock['checkpoint'] == plan['checkpoint'] and lock['seed'] == baseline['seed'] == 7
    assert lock['step_limit'] == baseline['step_limit'] == 520
    if stage == 'clean':
        selected = {key for group in lock['shards'][stage] for key in group}
        cases = {key: previous[key] for key in previous if key in selected}
        witnesses = {key: previous_witness[key] for key in cases}
    else:
        receipt = read(CLEAN)
        assert receipt['lock'] == sha(LOCK) and receipt['passed_clean'] and len(receipt['rows']) == 20
        cases, witnesses = qualified_cases(Path(lock['fresh_reset']))
    return lock, baseline, identity, cases, witnesses, plan


class Canonicalizer:
    def __init__(self, policy):
        self.identity = torch.eye(768, device=policy.ext.dino_proj.device)
        self.templates = {}
        self.teacher = policy.ext.teacher
        self.original_grid = camera.runner.old.teacher_grid
        self.datasets = read(screen.source.RAW)['tasks']
        self.cohorts = read(screen.LOCK)['cohorts']
        self.decision = None

    def describe(self, observation):
        return self.original_grid(self.teacher, observation, self.identity).cpu().numpy()

    def prepare(self, task, instruction):
        if task not in self.templates:
            cohort = dict(references=self.cohorts[task]['references'], probes=[])
            images = screen.load_frames(self.datasets[task], cohort)
            self.templates[task] = {episode: self.describe(camera.runner.old.CurrentObservation(*frame, instruction))
                                    for episode, frame in images.items()}
            print('loaded original clean references', task, len(images), flush=True)

    def intercept(self, task):
        self.decision = None
        templates = self.templates[task]

        def grid(model, current, projection):
            assert self.decision is None and model is self.teacher
            before = self.describe(current)
            episode = nearest_template(before[1], {key: vector[1] for key, vector in templates.items()})
            transform, evidence = correction(before[0], templates[episode][0])
            self.decision = dict(reference=episode, transform=transform.tolist(), **evidence)
            if evidence['applied']:
                local = camera.runner.old.CurrentObservation(warp_rgb(current.image, transform), current.wrist_image,
                                                             current.proprio, current.instruction)
            else:
                local = current
            return self.original_grid(model, local, projection)

        return patch.object(camera.runner.old, 'teacher_grid', grid)


def read_result(stage, variant, case, witness):
    role = 'retrieval' if variant == 'canonical' else variant
    paths = list(RUNS.glob(f"GPU_*/{stage}/{case['case_id']}/{variant}/{role}/verified.json"))
    if not paths:
        return None
    path, = paths
    result = camera.runner.checked_arm(path, case, sha(LOCK))
    assert result['variant'] == variant and result['first'] == witness
    if variant == 'canonical':
        decision = result['canonicalizer']
        task = result['localization_task']
        assert decision['reference'] in read(screen.LOCK)['cohorts'][task]['references']
        assert isinstance(decision['applied'], bool) and len(decision['transform']) == 3
    return result


def run_trial(stage, variant, policy, pipe, process, base, case, first, references, canonicalizer, job):
    out = base / variant / ('retrieval' if variant == 'canonical' else variant)
    out.mkdir(parents=True)
    policy.case = case
    policy.dest = out
    policy.arm_under_test = out.name
    policy.first_native = None if variant == 'native' else references['native']['first_packet']
    policy.expected_start = dict(observation={name: first[name] for name in camera.runner.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    task = str(policy.names[first['instruction']])
    if variant == 'canonical':
        canonicalizer.prepare(task, first['instruction'])
        with canonicalizer.intercept(task):
            result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), out)
        decision = canonicalizer.decision
        assert decision is not None
    else:
        result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), out)
        decision = None
    receipt = dict(execution=sha(LOCK), case=case['case_id'], arm=out.name, variant=variant, job=job, first=first,
                   first_packet=camera.runner.packet_trace(out / 'action_trace.jsonl', result['steps']),
                   choice=policy.choice, steps=result['steps'], success=result['success'], reason=result['termination_reason'],
                   canonicalizer=decision, localization_task=task,
                   assets={name: sha(out / name) for name in camera.runner.ARTIFACTS})
    write(out / 'verified.json', receipt)
    checked = read_result(stage, variant, case, first)
    print(case['case_id'], variant, checked['success'], decision, flush=True)
    return checked


@torch.no_grad()
def run(stage, slot):
    lock, baseline, identity, cases, witnesses, plan = inputs(stage)
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    fixture()
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"GPU_{allocation['JobId']}"
    out.mkdir()
    count = 0
    with (RUNS / f'{stage}_{slot}.lock').open('a') as guard, camera.policy_for(plan, baseline['threshold']) as policy:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        canonicalizer = Canonicalizer(policy)
        with camera.runner.renderer(out / 'renderer', policy.ext.rt.mode) as (process, pipe):
            for key in lock['shards'][stage][slot]:
                case, witness = cases[key], witnesses[key]
                variants = ('canonical',)
                if stage == 'fresh':
                    variants = ARMS if case['task_index'] % 2 == 0 else ('native', 'canonical', 'retrieval')
                rows = {variant: read_result(stage, variant, case, witness) for variant in variants}
                missing = [variant for variant, score in rows.items() if score is None]
                if not missing:
                    continue
                if stage == 'clean':
                    old = camera.verify_records(case, identity, baseline['threshold'])
                    rows.update({arm: old[arm] for arm in ARMS[:2]})
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Timed out checking two pre-action resets'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                first = evidence['first']
                assert first == evidence['second'] == witness
                assert all(row['first'] == first for row in rows.values() if row is not None)
                base = out / stage / key
                base.mkdir(parents=True)
                write(base / 'qualified_start.json', evidence)
                for variant in missing:
                    rows[variant] = run_trial(stage, variant, policy, pipe, process, base, case, first, rows,
                                              canonicalizer, allocation['JobId'])
                    count += 1
                if not rows['canonical']['canonicalizer']['applied']:
                    assert rows['canonical']['assets']['actions.npy'] == rows['retrieval']['assets']['actions.npy']
    write(out / 'completed.json', dict(lock=sha(LOCK), stage=stage, slot=slot, cases=lock['shards'][stage][slot],
                                      new_rollouts=count, plus_training_inputs=0))


def report(stage):
    lock, baseline, identity, cases, witnesses, _ = inputs(stage)
    rows = []
    for key, case in cases.items():
        variants = ('canonical',) if stage == 'clean' else ARMS
        arms = {variant: read_result(stage, variant, case, witnesses[key]) for variant in variants}
        if stage == 'clean':
            old = camera.verify_records(case, identity, baseline['threshold'])
            arms.update({arm: old[arm] for arm in ARMS[:2]})
        assert all(arms.values()) and all(record['first'] == witnesses[key] for record in arms.values())
        if not arms['canonical']['canonicalizer']['applied']:
            assert arms['canonical']['assets']['actions.npy'] == arms['retrieval']['assets']['actions.npy']
        rows.append(dict(case=key, category=case['category'], task=case['task_index'],
                         **{arm: dict(success=int(record['success']), steps=record['steps'], receipt=record['receipt'],
                                      decision=record.get('canonicalizer')) for arm, record in arms.items()}))
    groups = {}
    for category in sorted({row['category'] for row in rows}):
        group = [row for row in rows if row['category'] == category]
        paired = [dict(case=row['case'], task=row['task'], success=row['canonical']['success'],
                       native=row['native']['success'], retrieval=row['retrieval']['success']) for row in group]
        groups[category] = dict(cases=len(group), successes={arm: sum(row[arm]['success'] for row in group) for arm in ARMS},
                                corrected=sum(row['canonical']['decision']['applied'] for row in group),
                                paired={arm: camera.compare(paired, arm) for arm in ARMS[:2]})
    counts = groups['Clean']['successes']
    passed = counts['retrieval'] - counts['canonical'] <= lock['maximum_clean_net_losses']
    write(CLEAN if stage == 'clean' else INDEPENDENT,
          dict(lock=sha(LOCK), groups=groups, rows=rows, passed_clean=passed, plus_training_inputs=0,
               new_scored_rollouts=len(rows) * (1 if stage == 'clean' else 3)))
    print(stage, groups, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('first')
    parser.add_argument('second', nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(Path(args.first).resolve(), Path(args.second).resolve())
    elif args.mode == 'run':
        run(args.first, int(args.second))
    else:
        report(args.first)
