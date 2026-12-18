"""Run the frozen registration on the existing six-category Long router comparison."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import expanded_panel as original

from . import control, matching, screen


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'broad_lock.json'
RUNS = HERE / 'broad_runs'
TABLE = original.HERE / 'expanded_results/paired_cases.csv'
BASELINE = original.HERE / 'expanded_results/analysis.json'


def freeze():
    source = HERE / 'viewpoint.json'
    clean = HERE / 'clean.json'
    clean_result, result = read(clean), read(source)
    assert clean_result['passed_clean'] and clean_result['lock'] == result['lock'] == sha(control.LOCK)
    assert result['cases'] == 40 and result['candidates']['scene_only']['paired']['retrieval']['delta_points'] == 10.
    assert clean_result['candidates']['scene_only']['successes'] == clean_result['reference_successes']['retrieval']
    assert read(BASELINE)['case_table'] == sha(TABLE)
    panel = read(original.COMPARISON)
    assert panel['policy_checkpoint_identity'] == read(control.LOCK)['checkpoint']
    with TABLE.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == len({row['case'] for row in records}) == 140
    assert set(row['case'] for row in records) == {case['case'] for case in panel['cases']}
    binding = read(original.EXECUTION)
    srcs = (Path(__file__), HERE / 'broad_protocol.md', HERE / 'BROAD.sbatch', HERE / 'BROAD_REPORT.sbatch',
            clean, source, control.LOCK, screen.LOCK, TABLE, BASELINE, original.COMPARISON, original.EXECUTION,
            Path(original.__file__), Path(read(control.LOCK)['bank']))
    write(LOCK, dict(sources={str(path): sha(path) for path in srcs}, original_identity=sha(original.EXECUTION),
                     references={row['case']: {arm: row[f'{arm}_receipt'] for arm in ('native', 'retrieval', 'router')} for row in records},
                     checkpoint=read(control.LOCK)['checkpoint'], slots=binding['shards'], candidate='scene_only',
                     base_actor='appearance_router', clean_cases=20, ood_cases=120, plus_training_inputs=0,
                     same_checkpoint_and_raw_router=True, prior_baseline_scores_exposed=True))
    print('Locked the frozen scene-only fit on all 140 original Long comparison cases', sha(LOCK), flush=True)


def checked_inputs():
    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    _, plan, cases, _ = original.locked_inputs()
    identity, slots = original.checked_execution(cases)
    assert identity == lock['original_identity'] and plan['checkpoint'] == lock['checkpoint'] and slots == lock['slots']
    return lock, plan, cases


def existing(case):
    matches = list(RUNS.glob(f"GPU_*/{case['case_id']}/router/verified.json"))
    if not matches:
        return None
    path, = matches
    return original.checked_arm(path, case, sha(LOCK))


def old_records(lock, case):
    rows = {key: original.checked_arm(Path(path), case, lock['original_identity'])
            for key, path in lock['references'][case['case_id']].items()}
    router = rows['router']
    assert all(row['first'] == router['first'] for row in rows.values())
    assert router['assets']['actions.npy'] == rows[router['choice']]['assets']['actions.npy']
    return rows


def run(slot):
    import torch
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera
    from research_week_20261204.scene_visual import vision

    selection, plan, cases = checked_inputs()
    allocation = original.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    RUNS.mkdir(exist_ok=True)
    output = RUNS / f"GPU_{allocation['JobId']}"
    output.mkdir()
    with torch.no_grad(), camera.policy_for(plan, camera.read(camera.LOCK)['threshold']) as policy, ExitStack() as session:
        reg = screen.Registration(policy.ext.teacher)
        bank_path = Path(read(control.LOCK)['bank'])
        bank = {}
        front, project = original.old.teacher_grid, vision.project
        matrix, diagnostic = matching.IDENTITY, None

        def first_grid(model, current, projection):
            nonlocal matrix, diagnostic
            assert model is reg.model and diagnostic is None
            task = str(policy.names[current.instruction])
            if task not in bank:
                bank[task] = screen.read_bank(bank_path, task)
            fits, evidence = reg.estimate(current.image, current.wrist_image, current.proprio,
                                          policy.cal[current.instruction]['geometry'], bank[task], modes=('scene_only',))
            matrix, status = fits['scene_only']
            diagnostic = dict(evidence, **status, matrix=matrix.tolist())
            return front(model, current, projection)

        def observed_projection(points, pose, calibration, view):
            uv, seen = project(points, pose, calibration, view)
            return matching.coordinates(uv, seen, view, matrix)

        renderer = None
        failures = []
        for cid in selection['slots'][slot]:
            case = cases[cid]
            if existing(case) is not None:
                continue
            home = output / cid
            home.mkdir()
            try:
                if renderer is None:
                    renderer = session.enter_context(original.renderer(output / f'renderer_{len(failures)}', policy.ext.rt.mode))
                process, pipe = renderer
                previous = old_records(selection, case)
                witness = previous['router']['first']
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Repeated reset timed out before actions'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                assert evidence['first'] == evidence['second'] == witness
                write(home / 'qualified_start.json', evidence)
                target = home / 'router'
                target.mkdir()
                policy.case, policy.dest, policy.arm_under_test = case, target, 'router'
                policy.first_native = previous['native']['first_packet']
                policy.expected_start = dict(observation={key: witness[key] for key in original.OBSERVATION},
                                             physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                matrix, diagnostic = matching.IDENTITY, None
                with patch.object(original.old, 'teacher_grid', first_grid), patch.object(vision, 'project', observed_projection):
                    result = original.old.run_trial(policy, process, pipe, dict(case=case, first=witness), target)
                assert policy.choice == previous['router']['choice'] and policy.decision_score == previous['router']['score']
                if policy.choice == 'native':
                    assert diagnostic is None
                    diagnostic = dict(applied=False, reason='native_route', matrix=matching.IDENTITY.tolist())
                assert diagnostic is not None
                assets = {name: sha(target / name) for name in original.ARTIFACTS}
                if not diagnostic['applied']:
                    assert assets['actions.npy'] == previous['router']['assets']['actions.npy']
                record = dict(execution=sha(LOCK), case=cid, arm='router', variant='scene_registration_router',
                              job=allocation['JobId'], first=witness, first_packet=original.packet_trace(target / 'action_trace.jsonl', result['steps']),
                              choice=policy.choice, score=policy.decision_score, steps=result['steps'], success=result['success'],
                              reason=result['termination_reason'], assets=assets, decision=diagnostic)
                write(target / 'verified.json', record)
                assert existing(case) is not None
                print('verified broad', cid, case['category'], record['success'], diagnostic['reason'], flush=True)
            except Exception:
                failures.append(cid)
                write(home / 'infrastructure_error.json', dict(case=cid, scored=False, error=traceback.format_exc()))
                print('broad infrastructure error', cid, flush=True)
                session.close()
                renderer = None
    missing = [cid for cid in selection['slots'][slot] if existing(cases[cid]) is None]
    write(output / 'completed.json', dict(lock=sha(LOCK), slot=slot, missing=missing, infrastructure_errors=failures))
    assert not missing, missing


def report():
    from research_week_20261204.clean_appearance_router.analyze import compare

    lock, _, cases = checked_inputs()
    records = []
    for cid, case in cases.items():
        candidate = existing(case)
        assert candidate is not None and candidate['variant'] == 'scene_registration_router'
        previous = old_records(lock, case)
        assert candidate['first'] == previous['router']['first'] and candidate['choice'] == previous['router']['choice']
        if not candidate['decision']['applied']:
            assert previous['router']['assets']['actions.npy'] == candidate['assets']['actions.npy']
        records.append(dict(case=cid, category=case['category'], task=case['task_index'], success=int(candidate['success']),
                            native=int(previous['native']['success']), retrieval=int(previous['retrieval']['success']),
                            router=int(previous['router']['success']), choice=candidate['choice'], decision=candidate['decision'],
                            receipt=candidate['receipt']))
    assert len(records) == lock['clean_cases'] + lock['ood_cases']
    groups = {category: [row for row in records if row['category'] == category] for category in sorted({r['category'] for r in records})}
    assert len(groups) == 7 and all(len(rows) == 20 for rows in groups.values())
    groups['OOD'] = [row for row in records if row['category'] != 'Clean']
    baselines = ('native', 'retrieval', 'router')
    scores = {key: dict(cases=len(rows), applied=sum(row['decision']['applied'] for row in rows),
                        successes={arm: sum(row[arm] for row in rows) for arm in (*baselines, 'success')},
                        paired={arm: compare(rows, arm) for arm in baselines}) for key, rows in groups.items()}
    assert scores['OOD']['cases'] == lock['ood_cases']
    gaps = {arm: 100 * (scores['Clean']['successes'][arm] / 20 - scores['OOD']['successes'][arm] / 120) for arm in (*baselines, 'success')}
    write(HERE / 'broad_result.json', dict(lock=sha(LOCK), cases=len(records), new_rollouts=len(records), groups=scores,
                                             clean_minus_ood_points=gaps, plus_training_inputs=0, rows=records))
    print('Verified broad paired results', scores['OOD'], gaps, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    {'freeze': freeze, 'run': lambda: run(args.slot), 'report': report}[args.mode]()
