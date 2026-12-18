"""Read the clean-fitted gate on verified first frames from the exposed comparison."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from .qualify import CALIBRATION, DINO, FITTED, HERE, LOCK, WEEK, read, sha, write
from .score import scene_score, view_evidence


PANEL = WEEK / 'clean_appearance_router'
FROZEN = HERE / 'development_probe_lock.json'


def case_rows():
    path = PANEL / 'expanded_results/paired_cases.csv'
    manifest = read(path.with_name('analysis.json'))
    assert sha(path) == manifest['case_table'] and not manifest['coverage']['missing']
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row['case'] for row in rows}) == 140
    assert Counter(row['category'] for row in rows) == {name: group['n'] for name, group in manifest['groups'].items() if name != 'OOD'}
    return rows


def freeze(clean_result):
    result = read(clean_result)
    assert sha(LOCK) == result['lock'] and result['mode'] == 'full' and len(result['rows']) == 378
    assert result['metrics']['passed_clean_screen'] and result['metrics']['threshold'] is not None
    assert not any(result[key] for key in ('plus_rows', 'optimizer_updates', 'policy_rollouts'))
    clean_lock = read(LOCK)
    assert all(sha(Path(path)) == expected for path, expected in clean_lock['sources'].items())
    scores = PANEL / 'expanded_results/paired_cases.csv'
    policy = PANEL / 'fresh_panel_lock.json'
    renderer = PANEL.parents[1] / 'expanded_plus/environment.py'
    rows = case_rows()
    sources = (Path(__file__), HERE / 'DEVELOPMENT.sbatch', LOCK, clean_result, scores, scores.with_name('analysis.json'),
               renderer, policy, PANEL / 'appearance.py', PANEL / 'expanded_comparison_lock.json', PANEL / 'expanded_execution.json')
    sources += tuple(Path(row['native_receipt']) for row in rows)
    write(FROZEN, dict(sources={str(path): sha(path) for path in sources}, cases=[row['case'] for row in rows],
                       threshold=result['metrics']['threshold'], clean_fit=str(clean_result),
                       update='Veto retrieval only when the observed two-view disagreement exceeds the frozen threshold.',
                       scope='Exposed six-perturbation panel first observations. No policy actions or outcome-driven fitting.'))


def run(smoke=False):
    import numpy as np
    from PIL import Image
    import torch
    from transformers import Dinov2WithRegistersModel
    from expanded_plus.environment import bind_renderer, current_observation, initialized, signature
    from expanded_plus.protocol import checked
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation
    from research_week_20261204.clean_appearance_router.appearance import descriptors, evaluate, pack

    lock = read(FROZEN)
    assert all(sha(Path(path)) == expected for path, expected in lock['sources'].items())
    assert all(sha(Path(path)) == expected for path, expected in read(LOCK)['sources'].items())
    rows = case_rows()
    assert [row['case'] for row in rows] == lock['cases']
    calibration = read(CALIBRATION)['camera_calibration']
    models = read(FITTED / 'models.json')
    policy = read(PANEL / 'fresh_panel_lock.json')
    names = read(Path(policy['instruction_map']))['instruction_map']
    weights_path = Path(policy['weights'])
    assert sha(weights_path) == policy['sources'][str(weights_path)]
    appearance = read(weights_path)
    parameters = {task: pack(value) for task, value in appearance['models'].items()}
    cases = {case['case_id']: case for case in checked()['cases'] if case['case_id'] in lock['cases']}
    assert len(cases) == 140
    if smoke:
        first_clean = next(row for row in rows if row['category'] == 'Clean')
        first_camera = next(row for row in rows if row['category'] == 'Camera Viewpoints' and
                            row['native_job'] == first_clean['native_job'])
        rows = [first_clean, first_camera]
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = HERE / f"development_gpu_{allocation['JobId']}"
    device.mkdir()
    _, env_type = bind_renderer(device / 'renderer')
    encoder, loading = Dinov2WithRegistersModel.from_pretrained(str(DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 64**.5
    reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5
    count = 0
    with torch.no_grad(), (device / 'first_observations.jsonl').open('x', buffering=1) as log:
        for row in rows:
            cid = row['case']
            received = read(Path(row['native_receipt']))
            anchor = received['first']
            assert received['case'] == cid and received['arm'] == 'native'
            case = cases[cid]
            record = dict(case=cid, category=case['category'], task=case['task_index'])
            with initialized(env_type, case, 10) as (env, obs):
                actual = signature(env, obs, case)
                changed = [name for name in anchor if actual[name] != anchor[name]]
                if changed:
                    record.update(verified=False, mismatch_fields=changed)
                else:
                    rgb, wrist, pose = current_observation(obs)
                    instruction = actual['instruction']
                    task = str(names[instruction])
                    route_score = evaluate((rgb, wrist), parameters[task])
                    route = 'retrieval' if route_score > appearance['threshold'] else 'native'
                    assert route == row['choice'] and np.isclose(route_score, float(row['score']), rtol=0, atol=1e-12)
                    views = [np.asarray(Image.fromarray(image).resize((128, 128), Image.Resampling.BOX)) for image in (rgb, wrist)]
                    current = CurrentObservation(*views, pose, instruction)
                    grid = (teacher_grid(encoder, current, projection) @ reduction).reshape(2, 14, 14, 32).cpu().numpy()
                    score, _ = scene_score(view_evidence(grid, pose, calibration[instruction]['geometry'], models[task]))
                    veto = route == 'retrieval' and score is not None and score > lock['threshold']
                    record.update(verified=True, original=route, projected='native' if veto else route, veto=veto,
                                  geometry_score=score, appearance_score=route_score, first=actual)
                    count += 1
            log.write(json.dumps(record, allow_nan=False) + '\n')
            print(cid, 'matched first observation' if record['verified'] else 'reconstruction mismatch', flush=True)
    write(device / 'completed.json', dict(lock=sha(FROZEN), job=allocation['JobId'], smoke=smoke, exactly_bound_first_frames=count,
                                         cases=len(rows), observations=sha(device / 'first_observations.jsonl'),
                                         metrics_are_projected=True, new_policy_rollouts=0))
    if smoke:
        assert count == len(rows)


def report(directory):
    manifest = read(directory / 'completed.json')
    observations = directory / 'first_observations.jsonl'
    assert manifest['lock'] == sha(FROZEN) and manifest['observations'] == sha(observations)
    assert not manifest['smoke'] and manifest['metrics_are_projected'] and manifest['new_policy_rollouts'] == 0
    reading = [json.loads(line) for line in observations.read_text().splitlines()]
    rows = case_rows()
    assert [row['case'] for row in reading] == [row['case'] for row in rows]
    invalid = [row['case'] for row in reading if not row['verified']]
    assert len(invalid) == len(rows) - manifest['exactly_bound_first_frames']
    result = dict(complete=not invalid, invalid_reconstructions=invalid, measurements=manifest['exactly_bound_first_frames'])
    if not invalid:
        pairs = []
        for shadow, previous in zip(reading, rows):
            assert shadow['original'] == previous['choice']
            assert shadow['projected'] == ('native' if shadow['veto'] else previous['choice'])
            pairs.append(dict(case=previous['case'], group=previous['category'], veto=shadow['veto'],
                              original=int(previous['success']), projected=int(previous[shadow['projected']])))
        groups = {}
        for label in (*sorted({pair['group'] for pair in pairs}), 'OOD'):
            group = [p for p in pairs if p['group'] == label or (label == 'OOD' and p['group'] != 'Clean')]
            groups[label] = dict(cases=len(group), old=sum(p['original'] for p in group),
                                 projected=sum(p['projected'] for p in group), vetoes=sum(p['veto'] for p in group),
                                 wins=sum(p['projected'] > p['original'] for p in group),
                                 losses=sum(p['projected'] < p['original'] for p in group))
        result.update(groups=groups, pairs=pairs)
    write(directory / 'readback.json', dict(result, new_policy_rollouts=0, scope='Projected outcomes from the existing paired actors.'))
    print(result.get('groups', result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'smoke', 'run', 'report'))
    parser.add_argument('source', nargs='?', type=Path)
    args = parser.parse_args()
    if args.command == 'freeze':
        assert args.source is not None
        freeze(args.source.resolve())
    elif args.command in ('smoke', 'run'):
        run(smoke=args.command == 'smoke')
    else:
        assert args.source is not None
        report(args.source.resolve())
