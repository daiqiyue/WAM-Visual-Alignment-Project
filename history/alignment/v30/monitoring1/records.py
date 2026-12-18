"""Read measured standalone points and complete immutable update prefixes."""
import json
from pathlib import Path


PREFIX_FIELDS = ['step', 'sample', 'task_index', 'episode_index', 'augmentation']
COMMON_FIELDS = ['mean_action_loss', 'mean_background_action_loss',
                 'mean_official_optical_action_loss', 'mean_video_loss']


def prefix(directory, updates):
    result = []
    with (Path(directory) / 'updates.jsonl').open() as stream:
        for line in stream:
            if len(result) == updates:
                break
            result.append(json.loads(line))
    assert [r['step'] for r in result] == list(range(1, updates+1))
    return result


def validated_point(standalone, aggregate, step):
    # Per-step JSON contains samples but can omit step; JSONL has step/aggregates.
    assert aggregate['step'] == step
    assert standalone.get('step', step) == step
    assert len(standalone['samples']) == 20
    assert standalone['windows'] == aggregate['windows'] == 20
    assert standalone['episodes'] == aggregate['episodes'] == 10
    for key, value in aggregate.items():
        if key.startswith('mean_'):
            assert key in standalone and standalone[key] == value, key
    assert all(key in standalone for key in COMMON_FIELDS)
    return dict(standalone, step=step)


def point(directory, step):
    directory = Path(directory)
    standalone = json.loads((directory / f'validation_{step:05d}.json').read_text())
    with (directory / 'validation_curve.jsonl').open() as stream:
        matches = [r for line in stream if (r := json.loads(line))['step'] == step]
    assert len(matches) == 1
    return validated_point(standalone, matches[0], step)


def audit_inputs(updates, points):
    reference = next(iter(updates.values()))
    count = len(reference)
    reference_points = next(iter(points.values()))
    for name, records in updates.items():
        assert len(records) == count
        for a, b in zip(reference, records):
            assert all(a[k] == b[k] for k in PREFIX_FIELDS), (name, a['step'])
            assert (a['video_loss'] is None) == (b['video_loss'] is None)
        for a, b in zip(reference_points, points[name]):
            assert a['step'] == b['step']
            assert [(r['sample'], r['task_index']) for r in a['samples']] == [
                (r['sample'], r['task_index']) for r in b['samples']]
    return dict(passed=True, matched_settings=list(updates), retained_updates=count,
                windows=len({r['sample'] for r in reference}),
                episodes=len({(r['task_index'], r['episode_index']) for r in reference}),
                measured_validation_steps=[r['step'] for r in reference_points],
                rolled_back_resume_probes_excluded=True)
