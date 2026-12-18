"""Compare archived layout-control trajectories within donor-ID groups."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'mean_layout_control_results'
OUT = HERE / 'mean_layout_donor_readback.json'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def trajectory(path, record):
    action_path = path.with_name('actions.npy')
    trace_path = path.with_name('action_trace.jsonl')
    for p in (action_path, trace_path):
        assert digest(p) == record['assets'][p.name], p
    actions = np.load(action_path, allow_pickle=False)
    assert actions.shape == (record['steps'], 7) and len(actions) >= 8
    assert np.isfinite(actions).all()
    with trace_path.open() as source:
        first_packet = json.loads(next(source))
    assert first_packet['action_sha256'] == record['first_packet']
    keys = ('chunk', 'counter_before', 'video_seed', 'action_seed', 'shape')
    return actions, {key: first_packet[key] for key in keys}


def summarize(rows):
    wins = [r['case'] for r in rows if r['image'] > r['mean']]
    losses = [r['case'] for r in rows if r['image'] < r['mean']]
    return dict(cases=len(rows), image=sum(r['image'] for r in rows), mean=sum(r['mean'] for r in rows),
                wins=wins, losses=losses, changed_first_packet=sum(r['changed_first_packet'] for r in rows),
                equal_action_tape=sum(r['equal_action_tape'] for r in rows),
                median_xyz_first_packet_delta=float(np.median([r['xyz_first_packet_delta'] for r in rows])))


def main():
    summary = read(RESULTS / 'verified.json')
    mean_lock = HERE / 'mean_layout_control_lock.json'
    order_lock = HERE / 'order_replication_lock.json'
    assert summary['lock'] == digest(mean_lock) and read(mean_lock)['baseline'] == digest(order_lock)
    original_sources = read(order_lock)['sources']
    assert summary['plus_training_inputs'] == summary['optimizer_updates'] == 0
    with ZipFile(RESULTS / 'evidence.zip') as archive:
        archived_sources = json.loads(archive.read('SHA256.json'))
    manifest = RESULTS / 'paired.csv'
    assert digest(manifest) == summary['csv_sha256']
    with manifest.open(newline='') as source:
        pairs = list(csv.DictReader(source))
    assert len({r['case'] for r in pairs}) == len(pairs) == summary['paired_cases']
    active = [r for r in pairs if r['actor'] == 'retrieval']
    assert {r['case'] for r in active} == set(read(mean_lock)['active'])
    rows = []
    for pair in active:
        image, mean = [Path(pair[arm + '_receipt']) for arm in ('image', 'mean')]
        assert digest(image) == original_sources[str(image)]
        diagnostic = mean.with_name('layout_input.json')
        for path in (mean, diagnostic):
            assert digest(path) == archived_sources[str(path.relative_to(HERE))], path
        image_record, mean_record, layout = map(read, (image, mean, diagnostic))
        assert layout['verified_receipt'] == digest(mean)
        assert image_record['first'] == mean_record['first']
        assert image_record['checkpoint'] == mean_record['checkpoint']
        assert image_record['choice'] == mean_record['choice'] == pair['actor']
        assert image_record['score'] == mean_record['score']
        for arm, record in (('image', image_record), ('mean', mean_record)):
            assert record['case'] == pair['case'] and int(record['success']) == int(pair[arm])
        for key in ('mean_donor', 'visual_donor'):
            assert int(pair[key]) == layout[key]
        image_actions, image_seed = trajectory(image, image_record)
        mean_actions, mean_seed = trajectory(mean, mean_record)
        assert image_seed == mean_seed
        same_tape = np.array_equal(image_actions, mean_actions)
        if same_tape:
            assert pair['image'] == pair['mean']
        first_delta = image_actions[:8, :3] - mean_actions[:8, :3]
        rows.append(dict(case=pair['case'], category=pair['category'], task=int(pair['task']),
                         same_donor=layout['mean_donor'] == layout['visual_donor'],
                         image=int(pair['image']), mean=int(pair['mean']), equal_action_tape=bool(same_tape),
                         changed_first_packet=image_record['first_packet'] != mean_record['first_packet'],
                         xyz_first_packet_delta=float(np.abs(first_delta).mean())))
    ood = [r for r in rows if r['category'] != 'Clean']
    assert len(ood) == summary['groups']['OOD retrieval']['retrieval_cases']
    assert sum(not r['same_donor'] for r in ood) == summary['groups']['OOD retrieval']['donor_changed']
    groups = {'same_donor': summarize([r for r in ood if r['same_donor']]),
              'different_donor': summarize([r for r in ood if not r['same_donor']])}
    scope = ('Post hoc descriptive split from a paired intervention on the complete exposed panel. '
             'The image-selected donor is the archived shadow choice under the unchanged retrieval rule. '
             'The different-donor group jointly changes selection and retargeting.')
    with OUT.open('x') as handle:
        json.dump(dict(sources={str(p): digest(p) for p in (mean_lock, order_lock, manifest, RESULTS / 'verified.json')},
                       physical_trajectories_compared=2 * len(rows), groups=groups, rows=rows, new_rollouts=0,
                       optimizer_updates=0, scope=scope), handle, indent=2)
    print(groups)


if __name__ == '__main__':
    main()
