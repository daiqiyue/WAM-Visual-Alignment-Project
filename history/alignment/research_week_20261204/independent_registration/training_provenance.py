"""Recheck the clean episode and update provenance of the frozen study."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
ROOT = WEEK.parents[1]
ROUTER = WEEK / 'clean_appearance_router'
REGISTRATION = WEEK / 'spatial_camera_registration'
V184 = ROOT / 'alignment/v184_query_free_wrist_policy/production'


def sha(path):
    digest = sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def task_splits(train, valid, task, episodes):
    assert len(set(train)) == len(train) and len(set(valid)) == len(valid)
    for ids, split in ((train, 'train'), (valid, 'validation')):
        assert all(episodes[i]['split'] == split and episodes[i]['task_index'] == task for i in ids)


def verify_reference_data(episodes, clean_train, involved):
    policy = read(ROUTER / 'fresh_panel_lock.json')
    fit_path = Path(policy['weights']).with_name('verified.json')
    fit, weights = read(fit_path), Path(policy['weights'])
    assert policy['sources'][str(fit_path)] == sha(fit_path)
    assert fit['weights'] == policy['sources'][str(weights)] == sha(weights)
    assert fit['plus_training_inputs'] == read(weights)['plus_training_inputs'] == 0
    assert len(fit['sources']) == 10
    observed_train, observed_valid = set(), set()
    for path, expected in fit['sources'].items():
        assert sha(path) == expected
        table = read(path)
        assert {row['split'] for row in table['rows']} == {'train', 'validation'}
        train = [row['episode'] for row in table['rows'] if row['split'] == 'train']
        valid = [row['episode'] for row in table['rows'] if row['split'] == 'validation']
        task = table['task']
        task_splits(train, valid, task, episodes)
        observed_train.update(train)
        observed_valid.update(valid)
    assert observed_train == clean_train and len(observed_valid) == fit['heldout_clean'] == 70

    library = {name: expected for name, expected in policy['sources'].items() if name.endswith('/library.npz')}
    assert len(library) == 10
    library_train = set()
    for name, expected in library.items():
        path = Path(name)
        split = path.with_name('verified.json')
        assert sha(split) == policy['sources'][str(split)]
        record = read(split)
        assert sha(path) == expected == record['bank']
        task_splits(record['train_ids'], record['val_ids'], int(path.parent.name.removeprefix('task_')), episodes)
        library_train.update(record['train_ids'])
    assert library_train == clean_train

    screen_path = REGISTRATION / 'screen_lock.json'
    control = read(REGISTRATION / 'control_lock.json')
    screen = read(screen_path)
    bank = Path(control['bank'])
    receipt = read(bank.with_name('verified.json'))
    assert receipt['lock'] == sha(screen_path)
    assert screen['plus_inputs'] == receipt['plus_inputs'] == control['plus_training_inputs'] == 0
    assert screen['new_optimizer_updates'] == receipt['new_optimizer_updates'] == 0
    assert receipt['assets'][str(bank)] == sha(bank)
    refs = set()
    with np.load(bank, allow_pickle=False) as arrays:
        for task, entry in screen['cohorts'].items():
            assert arrays[f'ids_{task}'].tolist() == entry['references']
            task_splits(entry['references'], entry['probes'], int(task), episodes)
            refs.update(entry['references'])
    assert len(refs) == screen['original_clean_references'] == receipt['reference_training_episodes'] == 80
    involved.add(fit_path)
    involved.update((weights, screen_path, bank.with_name('verified.json'), REGISTRATION / 'control_lock.json'))
    return dict(router_train=len(observed_train), router_calibration_holdout=len(observed_valid),
                retrieval_library_train=len(library_train), registration_references=len(refs))


def verify_updates(lock, episodes, clean_train, involved):
    parent_path = V184 / 'plan.json'
    parent = read(parent_path)
    assert parent['original_clean_only']
    base = parent['matched_schedule']
    assert len(base) == 5000 and {row['window']['episode_index'] for row in base} == clean_train
    for row in base:
        for window in (row['window'], *([row['label']['window']] if row['label'] else [])):
            episode = episodes[window['episode_index']]
            assert episode['split'] == window['split'] == 'train' and episode['task_index'] == window['task_index']
            assert 0 <= window['frame'] < episode['length']
    plan_path = ROUTER / 'replica_training_lock.json'
    plan = read(plan_path)
    assert plan['original_clean_only'] and plan['pretrained_and_first_5000_updates_shared']
    preflight_path = ROUTER / 'replication_input_preflight.json'
    assert sha(preflight_path) == plan['sources'][str(preflight_path)]
    orders = read(preflight_path)
    assert orders['parent_checkpoint']['sha256'] == parent['base_sha']
    assert plan['source_plan'] == parent['identity_sha256']
    result = {}
    for order in ('0', '1', '2'):
        if order == '0':
            done_path, = V184.glob('GPU_*/completed.json')
            schedule = base
        else:
            done_path, = (ROUTER / f'replica_training/order_{order}').glob('*/completed.json')
            blocks = orders['replicas'][order]['four_step_block_permutation']
            assert sorted(blocks) == list(range(1250))
            sequence = [base[4 * block + offset] for block in blocks for offset in range(4)]
            schedule = [dict(row, index=5000 + i) for i, row in enumerate(sequence)]
            serialized = json.dumps(schedule, sort_keys=True, separators=(',', ':')).encode()
            assert sha256(serialized).hexdigest() == plan['schedule'][order]
        done = read(done_path)
        assert done.get('clean_only', done.get('original_clean_only')) and done['new_rollouts'] == 0
        assert done['plan'] == (plan if order != '0' else parent)['identity_sha256']
        trace = done_path.with_name('updates.jsonl')
        assert sha(trace) == done.get('update_log', done.get('updates_sha256'))
        logged = [json.loads(line) for line in trace.read_text().splitlines()]
        assert len(logged) == len(schedule)
        for row, expected in zip(logged, schedule, strict=True):
            assert row['step'] == expected['index'] + 1 and row['key'] == expected['reference']['key']
            assert (row['auxiliary'] is not None) == bool(expected['label'])
        ckpt = done['point']['receipt']
        assert done['point']['step'] == 10_000
        assert sha(ckpt['path']) == ckpt['sha256'] == lock['checkpoints'][order]['digest']
        involved.add(done_path)
        result[order] = dict(updates=len(logged), labeled=sum(bool(row['label']) for row in schedule),
                             clean_train_episodes=len(clean_train), checkpoint_sha256=ckpt['sha256'])
    involved.update((parent_path, plan_path, preflight_path))
    return result


def main():
    path = HERE / 'execution.json'
    lock = read(path)
    assert lock['plus_training_inputs'] == 0
    assert all(sha(source) == expected for source, expected in lock['sources'].items())
    split_path = ROOT / 'dataset_split_v3.json'
    split = read(split_path)
    assert split['repo_id'] == 'IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot'
    episodes = {row['episode_index']: row for row in split['episodes']}
    assert len(episodes) == len(split['episodes']) == 379
    assert Counter(row['split'] for row in episodes.values()) == {'train': 308, 'validation': 71}
    clean_train = {idx for idx, row in episodes.items() if row['split'] == 'train'}
    involved = {path, split_path}
    references = verify_reference_data(episodes, clean_train, involved)
    updates = verify_updates(lock, episodes, clean_train, involved)
    result = dict(execution=sha(path), dataset=split['repo_id'], data_revision=split['revision'],
                  clean_train=len(clean_train), split_validation=len(episodes) - len(clean_train), references=references,
                  retained_updates=updates, source_hashes={str(file): sha(file) for file in sorted(involved)},
                  scope='Audited retained updates 5001–10000 and deployed clean reference sets. The three orders share the original initialization and first 5000 updates. The released checkpoint previously saw libero_all.',
                  new_rollouts=0, new_updates=0)
    with (HERE / 'training_provenance.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(references, updates)


if __name__ == '__main__':
    main()
