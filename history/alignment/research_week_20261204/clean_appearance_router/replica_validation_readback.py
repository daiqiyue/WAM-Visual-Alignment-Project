"""Match complete clean validation readbacks at fixed continuation steps."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

from .paired_routing_analysis import file_digest


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[1] / 'v184_query_free_wrist_policy/production/GPU_7205171'


def read(path):
    return json.loads(path.read_text())


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source(step, order):
    if order == 0:
        path = ORIGINAL / f'validation_{step}.json'
        proof = ORIGINAL / ('midpoint_independent_readback.json' if step == 7500 else 'completed.json')
        item = read(proof)
        if step == 7500:
            path_key, = [key for key in item['sources_sha256'] if Path(key).name == path.name]
            expected = item['sources_sha256'][path_key]
        else:
            expected = item['point']['validation_sha256']
        assert expected == file_digest(path)
        return read(path), dict(path=str(path), digest=expected, proof=file_digest(proof))

    runs = HERE / 'replica_training' / f'order_{order}'
    record, = runs.glob(f'*/checkpoint_{step:05}.json')
    checkpoint = read(record)
    assert checkpoint['step'] == step and checkpoint['coverage']['retained_updates'] == step - 5000
    assert checkpoint['exact_parameter_optimizer_rng_roundtrip'] and checkpoint['physical_action_roundtrip']
    receipt = checkpoint['receipt']
    path = Path(receipt['path'])
    assert path.stat().st_size == receipt['bytes'] and checkpoint_digest(path) == receipt['sha256']
    validation = Path(checkpoint['validation'])
    expected = checkpoint['validation_sha256']
    assert file_digest(validation) == expected
    return read(validation), dict(path=str(validation), digest=expected, proof=file_digest(record),
                                 checkpoint=receipt['sha256'], retained_updates=checkpoint['coverage']['retained_updates'])


def measure(data):
    action = {row['key']: row for row in data['action']}
    motion = {(row['window']['episode_index'], row['window']['frame']): row for row in data['motion']}
    assert len(action) == len(data['action']) == 142 and len(motion) == len(data['motion']) == 233
    assert all(row['window']['split'] == 'validation' for row in motion.values())
    errors = defaultdict(list)
    for (episode, _), row in motion.items():
        assert len(row['pixels']) == 2
        errors[episode].extend(row['pixels'])
    hits = sum(value <= 256 / 14 for group in errors.values() for value in group)
    check = dict(action_mae=mean(row['mae'] for row in action.values()),
                 first_four=mean(row['first_four'] for row in action.values()),
                 clean_correspondence_accuracy=hits / 466,
                 clean_episode_macro_px=mean(mean(group) for group in errors.values()))
    assert all(abs(data[key] - value) < 1e-12 for key, value in check.items())
    return action, motion, dict(check, correspondence_hits=hits, correspondence_total=466)


def check(step, orders):
    baseline, base_source = source(step, 0)
    reference_actions, reference_motion, ref = measure(baseline)
    rows = {'original': dict(metrics=ref, source=base_source)}
    for order in orders:
        sample, sample_source = source(step, order)
        actions, motion, metrics = measure(sample)
        assert reference_actions.keys() == actions.keys() and reference_motion.keys() == motion.keys()
        assert all(motion[key]['window'] == reference_motion[key]['window'] for key in reference_motion)
        deltas = [actions[key]['mae'] - reference_actions[key]['mae'] for key in reference_actions]
        rows[f'order_{order}'] = dict(metrics=metrics, source=sample_source, action_windows_improved=sum(d < 0 for d in deltas),
                                     action_windows_degraded=sum(d > 0 for d in deltas), mean_action_mae_delta=mean(deltas))
    return dict(step=step, rows=rows, scope='Fixed clean validation. Action metrics use the same 142 windows. '
                'Wrist localization uses 233 windows. Reading these points adds zero policy rollout scores.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int, choices=(7500, 10000))
    parser.add_argument('--orders', type=int, choices=(1, 2), nargs='*', default=(1, 2))
    args = parser.parse_args()
    print(json.dumps(check(args.step, args.orders), indent=2))
