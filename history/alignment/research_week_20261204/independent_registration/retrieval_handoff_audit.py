"""Read archived actions to locate the transition from retrieval to Cosmos control."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BANK = WORK / 'scene_visual' / 'bank_7557976'
REFERENCE = WORK / 'scene_retrieval_alignment' / 'full_panel_results' / 'verified.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def historical():
    result = read(REFERENCE)
    trials = []
    for row in result['rows']:
        path = Path(row['evidence'])
        rec = read(path)
        assert (rec['case'], rec['source'], rec['steps'], rec['success']) == (
            row['case'], row['donor'], row['steps'], row['retrieval'])
        actions = path.with_name('actions.npy')
        assert digest(actions) == rec['actions']
        assert len(np.load(actions)) == rec['steps'] and rec['horizon'] > 0
        native_steps = max(0, rec['steps'] - rec['horizon'])
        trials.append(dict(case=row['case'], category=row['category'], steps=rec['steps'], success=rec['success'],
                           horizon=rec['horizon'], native_steps=native_steps, receipt=str(path)))
    assert len(trials) == len({row['case'] for row in trials}) == 140
    segments = {'Clean': [row for row in trials if row['category'] == 'Clean'],
                'OOD': [row for row in trials if row['category'] != 'Clean']}
    report = {}
    for split, rows in segments.items():
        report[split] = dict(cases=len(rows), successful=sum(x['success'] for x in rows),
                             native_executed=sum(x['native_steps'] > 0 for x in rows),
                             successful_after_native=sum(x['success'] and x['native_steps'] > 0 for x in rows),
                             native_commands=sum(x['native_steps'] for x in rows),
                             all_commands=sum(x['steps'] for x in rows))
    return dict(by_split=report, source_sha256=digest(REFERENCE), cases=trials)


def donor_schedules():
    bank = {}
    for task in range(10):
        path = BANK / f'task_{task}' / 'library.npz'
        split = read(path.with_name('verified.json'))
        assert digest(path) == split['bank'] and set(split['train_ids']).isdisjoint(split['val_ids'])
        with np.load(path) as data:
            bank[task] = {episode: data[f'e{episode}_cmd'][:, 6].copy() for episode in split['train_ids']}
    assert sum(map(len, bank.values())) == 308
    return bank


def retrieve(order, case, arm, identity):
    path, = (HERE / 'runs' / f'order_{order}').glob(f'GPU_*/{case}/{arm}/verified.json')
    receipt = read(path)
    assert (receipt['execution'], receipt['order'], receipt['case'], receipt['choice']) == (
        identity, order, case, 'retrieval')
    file = path.with_name('actions.npy')
    assert digest(file) == receipt['assets']['actions.npy']
    return np.load(file), receipt, str(path)


def handoff_orders(case, bank, task_map, lock, identity, arm):
    (a, x, one), (b, y, two) = [retrieve(order, case, arm, identity) for order in (0, 1)]
    assert x['first'] == y['first'] and x['first_packet'] == y['first_packet']
    common = min(len(a), len(b))
    first = int(np.flatnonzero(np.any(a[:common] != b[:common], axis=1))[0])
    task = task_map[lock['records'][case]['witness']['instruction']]
    candidates = [ep for ep, schedule in bank[task].items()
                  if len(schedule) == first and np.array_equal(schedule, a[:first, 6])]
    return dict(case=case, arm=arm, differing_command_index=first, clean_donor_candidates=candidates,
                success=[x['success'], y['success']], receipts=[one, two])


def audit(source):
    identity = digest(HERE / 'execution.json')
    lock = read(HERE / 'execution.json')
    checked = read(source)
    assert checked['execution'] == identity and checked['orders'] == [0, 1]
    code = WORK / 'scene_retrieval_alignment' / 'direct.py'
    frozen_code = read(WORK / 'clean_appearance_router' / 'fresh_panel_lock.json')['sources'][str(code)]
    assert frozen_code == digest(code)
    tasks = read(WORK / 'motion_direct' / 'clean_motion_weights.json')['instruction_map']
    bank = donor_schedules()
    pairs = []
    for row in checked['rows']:
        if not row['action_equal']['retrieval']:
            pairs.append(handoff_orders(row['case'], bank, tasks, lock, identity, 'retrieval'))
        if not row['outcome_equal']['registered'] and not row['action_equal']['registered']:
            path = handoff_orders(row['case'], bank, tasks, lock, identity, 'registered/router')
            a,b = [read(Path(p)) for p in path['receipts']]
            assert a['registration']['matrix'] == b['registration']['matrix']
            pairs.append(path)
    return dict(scope='Read-only comparison of archived results. Horizon matches use the donor gripper schedule. '
                      'A success after fallback does not identify which component was necessary.',
                code_sha256=frozen_code, independent_lock=identity, identity_readback=digest(source),
                historical=historical(), executed_prefixes=pairs)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = audit(args.source)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(result['historical']['by_split'])
    prefixes = result['executed_prefixes']
    print('Different actions with matched gripper schedules at the handoff',
          sum(bool(row['clean_donor_candidates']) for row in prefixes), 'of', len(prefixes))
