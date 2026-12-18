"""Count the same grasp labels on held-out original clean demonstrations."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os

import numpy as np

from . import grasp_alignment_coverage as coverage


SHARDS = 5
TRAIN = coverage.HERE / 'grasp_alignment_coverage_CPU_7599373/verified.json'


def run(root, shard):
    import h5py
    from research_week_20261204.background_carry_correction.early_visual import RetryRangeFile

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    raw_plan = coverage.read(coverage.LABELS / 'plan.json')
    label_proof = coverage.read(coverage.LABELS / 'verified.json')
    training = coverage.read(TRAIN)
    train_ids = {row['episode'] for row in training['training_records']}
    assert len(train_ids) == 308 and raw_plan['original_clean_only'] and label_proof['original_clean_only']
    out = root / f'shard_{shard}'
    out.mkdir()
    sources = {str(path): coverage.digest(path) for path in (TRAIN, Path(__file__), Path(coverage.__file__),
                                                             coverage.LABELS / 'plan.json', coverage.LABELS / 'verified.json')}
    rows = []
    for task in range(shard, 10, SHARDS):
        spec = raw_plan['tasks'][str(task)]
        assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
        labels, = coverage.LABELS.glob(f'CPU_*_t{task}/completed.json')
        checksum = coverage.digest(labels)
        assert label_proof['sources'][str(labels)] == checksum
        sources[str(labels)] = checksum
        records = {r['episode']: r for r in spec['records'] if r['split'] == 'validation'}
        examples = {r['episode']: r for r in coverage.read(labels)['rows'] if r['split'] == 'validation'}
        assert set(records) == set(examples) and not set(records) & train_ids
        with RetryRangeFile(spec['url'], byte_limit=128 * 1024**2) as source, h5py.File(source, 'r') as database:
            for episode, record in sorted(records.items()):
                example = examples[episode]
                assert record['raw_demo'] == example['raw_demo']
                group = database['data'][record['raw_demo']]
                actions = group['actions'][:]
                receipt = Path(record['source_input']).resolve()
                assert coverage.digest(receipt) == record['source_input_sha256']
                sources[str(receipt)] = record['source_input_sha256']
                with np.load(receipt, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(actions[saved['raw_frames']], saved['expert_actions'])
                poses = np.c_[group['obs/ee_states'][:], group['obs/gripper_states'][:]][:len(actions) - 1]
                frames = coverage.train_frames(example, actions[1:], poses)
                rows.append(dict(task=task, episode=episode, raw_demo=record['raw_demo'], frames=frames))
                print('Independent clean command registration', task, episode, len(frames), flush=True)
    with (out / 'verified.json').open('x') as handle:
        json.dump(dict(sources=sources, rows=rows, plus_training_inputs=0, optimizer_updates=0), handle, indent=2)


def report(root):
    training = coverage.read(TRAIN)
    rows = []
    for shard in range(SHARDS):
        proof = coverage.read(root / f'shard_{shard}' / 'verified.json')
        assert proof['optimizer_updates'] == proof['plus_training_inputs'] == 0
        assert all(coverage.digest(Path(path)) == sha for path, sha in proof['sources'].items())
        rows.extend(proof['rows'])
    ids = {row['episode'] for row in rows}
    assert len(rows) == len(ids) == 71
    assert ids == {row['episode'] for row in training['validation']['records']}
    summary = coverage.summarize(rows)
    with (root / 'verified.json').open('x') as handle:
        json.dump(dict(train_coverage=coverage.digest(TRAIN), validation=summary, validation_records=rows,
                       scored_rollouts=0, optimizer_updates=0, plus_training_inputs=0), handle, indent=2)
    print('Independent clean closed-command coverage', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'report'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--shard', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
