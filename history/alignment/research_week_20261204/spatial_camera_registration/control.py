"""Run verified paired LIBERO clean and viewpoint rollouts with live landmark registration."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.kinematic_camera_calibration import translation_control as previous
from research_week_20261204.placement_pose_retrieval import live as reference

from . import matching, screen


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'control_lock.json'
RUNS = HERE / 'runs'
CANDIDATES = ('scene_flange', 'scene_only')


def freeze(receipt):
    matching.fixtures()
    passes = read(receipt)
    assert passes['lock'] == sha(screen.LOCK) and passes['passed_for_clean_policy_check']
    assert passes['plus_inputs'] == passes['new_policy_rollouts'] == passes['new_optimizer_updates'] == 0
    assert all(sha(Path(path)) == value for path, value in passes['assets'].items())
    bank, = [Path(path) for path in passes['assets'] if Path(path).suffix == '.npz']
    old = read(previous.LOCK)
    assert old['clean_cases'] == 20 and old['exposed_development_viewpoints'] == 40 and old['plus_training_inputs'] == 0
    paths = (Path(__file__), HERE / 'CONTROL.sbatch', HERE / 'REPORT.sbatch', HERE / 'protocol.md',
             receipt, bank, screen.LOCK, previous.LOCK, reference.LOCK, Path(screen.__file__), Path(matching.__file__),
             Path(reference.__file__), previous.HERE / 'translation_clean.json', previous.HERE / 'translation_viewpoint.json')
    write(LOCK, dict(sources=dict(read(screen.LOCK)['sources'], **{str(path): sha(path) for path in paths}),
                     groups=old['groups'], bank=str(bank), checkpoint=old['checkpoint'], candidates=list(CANDIDATES),
                     max_clean_regressions=1, plus_training_inputs=0, clean_cases=20, exposed_viewpoint_cases=40, seed=7))
    print('Locked matched clean and exposed viewpoint controls', sha(LOCK), flush=True)


def inputs(stage):
    lock = read(LOCK)
    assert all(sha(Path(path)) == expected for path, expected in lock['sources'].items())
    roles = tuple(lock['candidates'])
    if stage == 'viewpoint':
        clean = read(HERE / 'clean.json')
        assert clean['lock'] == sha(LOCK) and clean['passed_clean'] and clean['cases'] == lock['clean_cases']
        roles = tuple(clean['qualified_variants'])
        assert 'scene_flange' in roles and set(roles) <= set(lock['candidates'])
    return lock, roles, reference.get_cases()


def checked_candidate(camera, stage, candidate, case, witness):
    paths = list(RUNS.glob(f"GPU_*/{stage}/{case['case_id']}/{candidate}/verified.json"))
    if not paths:
        return None
    path, = paths
    result = camera.runner.checked_arm(path, case, sha(LOCK))
    assert result['variant'] == candidate and result['first'] == witness
    return result


def run(stage, slots):
    import torch
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera
    from research_week_20261204.scene_visual import vision

    lock, variants, (old, cases, witnesses) = inputs(stage)
    _, _, _, _, plan = camera.inputs()
    assert lock['checkpoint'] == plan['checkpoint']
    assert slots and len(set(slots)) == len(slots)
    keys = [key for slot in slots for key in lock['groups'][stage][slot]]
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    matching.fixtures()
    RUNS.mkdir(exist_ok=True)
    output = RUNS / f"GPU_{allocation['JobId']}"
    output.mkdir()
    count = 0
    with torch.no_grad(), camera.policy_for(plan, camera.read(camera.LOCK)['threshold']) as policy:
        reg = screen.Registration(policy.ext.teacher)
        bank_path = Path(lock['bank'])
        library = {}
        original_grid = camera.runner.old.teacher_grid
        original_project = vision.project
        episode_variant = None
        matrix, diagnostic = matching.IDENTITY, None

        def grid(model, current, projection):
            nonlocal matrix, diagnostic
            assert model is reg.model and diagnostic is None
            task = str(policy.names[current.instruction])
            geometry = policy.cal[current.instruction]['geometry']
            if task not in library:
                library[task] = screen.read_bank(bank_path, task)
            fits, common = reg.estimate(current.image, current.wrist_image, current.proprio, geometry,
                                        library[task], modes=(episode_variant,))
            matrix, fit = fits[episode_variant]
            diagnostic = dict(common, **fit, matrix=matrix.tolist())
            return original_grid(model, current, projection)

        def project(points, pose, calibration, view):
            uv, seen = original_project(points, pose, calibration, view)
            return matching.coordinates(uv, seen, view, matrix)

        with camera.runner.renderer(output / 'renderer', policy.ext.rt.mode) as (process, pipe):
            for key in keys:
                case, witness = cases[key], witnesses[key]
                base = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(old['prior_lock'])))
                        for arm, path in old['refs'][key].items()}
                assert all(record['first'] == witness for record in base.values())
                prior = {arm: checked_candidate(camera, stage, arm, case, witness) for arm in variants}
                if all(prior.values()):
                    continue
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Repeated registration reset timed out'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                first = evidence['first']
                assert first == witness == evidence['second']
                parent = output / stage / key
                parent.mkdir(parents=True)
                write(parent / 'qualified_start.json', evidence)
                for episode_variant in variants:
                    if prior[episode_variant] is not None:
                        continue
                    target = parent / episode_variant
                    target.mkdir()
                    policy.case, policy.dest, policy.arm_under_test = case, target, 'retrieval'
                    policy.first_native = base['native']['first_packet']
                    policy.expected_start = dict(observation={name: first[name] for name in camera.runner.OBSERVATION},
                                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                    matrix, diagnostic = matching.IDENTITY, None
                    with patch.object(camera.runner.old, 'teacher_grid', grid), patch.object(vision, 'project', project):
                        result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), target)
                    assert diagnostic is not None
                    assets = {name: sha(target / name) for name in camera.runner.ARTIFACTS}
                    if not diagnostic['applied']:
                        assert assets['actions.npy'] == base['retrieval']['assets']['actions.npy']
                    record = dict(execution=sha(LOCK), case=key, arm='retrieval', variant=episode_variant,
                                  job=allocation['JobId'], first=first, choice=policy.choice, steps=result['steps'],
                                  success=result['success'], decision=diagnostic, reason=result['termination_reason'],
                                  assets=assets, first_packet=camera.runner.packet_trace(target / 'action_trace.jsonl', result['steps']))
                    write(target / 'verified.json', record)
                    assert checked_candidate(camera, stage, episode_variant, case, witness) is not None
                    count += 1
                    print('spatial registration', stage, key, episode_variant, record['success'], diagnostic, flush=True)
    write(output / 'completed.json', dict(lock=sha(LOCK), stage=stage, slots=slots, scored_rollouts=count))


def report(stage):
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    lock, variants, (old, cases, witnesses) = inputs(stage)
    onepoint = read(previous.HERE / f'translation_{stage}.json')
    assert onepoint['lock'] == sha(previous.LOCK)
    literal = {row['case']: row for row in onepoint['rows']}
    canonical = read(reference.PRIOR / 'independent_control.json')
    assert canonical['lock'] == sha(Path(old['prior_lock']))
    historical = {row['case']: row for row in canonical['rows']}
    rows = []
    for key in (key for group in lock['groups'][stage] for key in group):
        case = cases[key]
        witness = witnesses[key]
        match = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(old['prior_lock'])))
                 for arm, path in old['refs'][key].items()}
        match['flange_translation'] = camera.runner.checked_arm(Path(literal[key]['receipt']), case, sha(previous.LOCK))
        match['prior_canonical'] = camera.runner.checked_arm(Path(historical[key]['canonical']['receipt']), case, sha(Path(old['prior_lock'])))
        assert all(record['first'] == witness for record in match.values())
        records = {variant: checked_candidate(camera, stage, variant, case, witness) for variant in variants}
        assert all(records.values())
        for outcome in records.values():
            assert outcome['first'] == witness
            if not outcome['decision']['applied']:
                assert outcome['assets']['actions.npy'] == match['retrieval']['assets']['actions.npy']
        rows.append(dict(case=key, task=case['task_index'], **{arm: int(row['success']) for arm, row in dict(match, **records).items()},
                         candidate={arm: dict(receipt=row['receipt'], decision=row['decision']) for arm, row in records.items()}))
    assert len(rows) == lock['clean_cases' if stage == 'clean' else 'exposed_viewpoint_cases']
    comparators = ('native', 'retrieval', 'flange_translation', 'prior_canonical')
    summaries = {}
    qualified = []
    for variant in variants:
        data = [dict(row, success=row[variant]) for row in rows]
        losses = sum(row['retrieval'] > row[variant] for row in rows)
        if stage == 'clean' and losses <= lock['max_clean_regressions']:
            qualified.append(variant)
        summaries[variant] = dict(successes=sum(row[variant] for row in rows),
                                  applied=sum(row['candidate'][variant]['decision']['applied'] for row in rows),
                                  paired={arm: camera.compare(data, arm) for arm in (*comparators, *[v for v in variants if v != variant])})
    outcome = dict(lock=sha(LOCK), cases=len(rows), new_rollouts=len(rows)*len(variants), rows=rows, variants=list(variants),
                   candidates=summaries, reference_successes={arm: sum(row[arm] for row in rows) for arm in comparators},
                   plus_training_inputs=0)
    if stage == 'clean':
        outcome.update(passed_clean='scene_flange' in qualified, qualified_variants=qualified)
    write(HERE / f'{stage}.json', outcome)
    print('Completed verified registration', stage, {arm: (s['successes'], s['applied']) for arm, s in summaries.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('first')
    parser.add_argument('slots', type=int, nargs='*')
    a = parser.parse_args()
    {'freeze': lambda: freeze(Path(a.first).resolve()), 'run': lambda: run(a.first, a.slots),
     'report': lambda: report(a.first)}[a.mode]()
