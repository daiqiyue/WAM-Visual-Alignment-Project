"""Use the established router receipt directory and retain complete trial tapes."""

from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import control, development, visual
from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic.closure_timing import BANK, INSTRUCTIONS


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'development_recovery_lock.json'
ORIGINAL_RUN_ARM = development.base.run_arm
CHECK = development.base.renderer.checked_arm


def freeze():
    original = read(development.LOCK)
    assert original['plus_training_inputs'] == 0
    labels = {r['episode']: r for r in visual.clean_rows(read(Path(read(visual.LOCK)['label_proof'])))
              if r['split'] == 'train'}
    names = read(INSTRUCTIONS)['instruction_map']
    traces = sorted((development.RUNS / 'GPU_7602775').glob('*/pinch_proprio_xyz/verified.json'))
    assert len(traces) == 2
    retain = {}
    sources = {p: sha(p) for p in (Path(__file__), HERE / 'RECOVER_DEVELOPMENT.sbatch', development.LOCK,
                                  visual.LOCK, INSTRUCTIONS)}
    for path in traces:
        record = read(path)
        cell = original['records'][record['case']]
        earlier = read(Path(cell['original']))
        assert record['method'] == 'pinch_proprio_xyz'
        assert record['execution'] == sha(development.LOCK)
        assert record['first'] == earlier['first'] and record['choice'] == earlier['choice']
        paths = {path.with_name(name): digest for name, digest in record['assets'].items()}
        assert all(sha(p) == d for p, d in paths.items())
        sources.update(paths)
        sources[path] = sha(path)
        baseline = np.load(Path(cell['original']).with_name('actions.npy'), allow_pickle=False)
        produced = np.load(path.with_name('actions.npy'), allow_pickle=False)
        affected = None
        if np.array_equal(produced, baseline):
            assert record['success'] == earlier['success']
        else:
            assert record['choice'] == 'retrieval'
            task = names[record['first']['instruction']]
            bank_path = BANK / f'task_{task}/library.npz'
            split = read(bank_path.with_name('verified.json'))
            assert split['bank'] == sha(bank_path)
            sources[bank_path] = sha(bank_path)
            with np.load(bank_path, allow_pickle=False) as bank:
                donors = []
                for e in split['train_ids']:
                    jaw = bank[f'e{e}_cmd'][:, 6]
                    n = min(len(jaw), len(baseline))
                    if np.array_equal(jaw[:n], baseline[:n, 6]):
                        donors.append(e)
                donor, = donors
            label = labels[donor]
            begin, end = control.limits(label['close'], label['contact'], label['reopen'])
            np.testing.assert_array_equal(produced[:begin], baseline[:begin])
            np.testing.assert_array_equal(produced[begin:end, 6], baseline[begin:end, 6])
            changed = sum(not np.array_equal(produced[k:k+8], baseline[k:k+8])
                          for k in range(begin, min(end, len(baseline), len(produced)), 8))
            assert changed
            affected = dict(task=task, donor=donor, role=label['role'], begin=begin, end=end,
                            changed_packets=changed, report_reconstructed_from_actions=True)
        retain[f'{record["case"]}/{record["method"]}'] = dict(receipt=str(path), grasp=affected)
    write(LOCK, dict(original_lock=sha(development.LOCK), sources={str(p):d for p,d in sources.items()},
                     retained=retain, plus_training_inputs=0))


def checked():
    contract = read(LOCK)
    assert contract['original_lock'] == sha(development.LOCK)
    assert all(sha(Path(p)) == digest for p,digest in contract['sources'].items())
    assert contract['plus_training_inputs'] == 0
    return contract


def recover_receipt(retained, folder, case, identity):
    receipt = Path(retained['receipt'])
    record = read(receipt)
    assert record['case'] == case['case_id'] and record['execution'] == identity
    folder.mkdir(parents=True)
    for name, expected in record['assets'].items():
        original = receipt.with_name(name)
        assert sha(original) == expected
        os.link(original.resolve(), folder / name)
    normalized = folder / 'verified.json'
    write(normalized, dict(record, arm='router', source_receipt=str(receipt)))
    return CHECK(normalized, case, identity)


def route_directory(contract):
    def corrected(case, canonical, condition, method, first_native, policy, registration,
                  process, pipe, dest, identity, checkpoint):
        folder = dest / 'router'
        key = f'{case["case_id"]}/{method}'
        if key in contract['retained']:
            saved = contract['retained'][key]
            result = recover_receipt(saved, folder, case, identity)
            assert result['first'] == canonical and result['checkpoint'] == checkpoint
            policy.grasp_report = saved['grasp']
        else:
            result = ORIGINAL_RUN_ARM(case, canonical, condition, method, first_native, policy,
                                      registration, process, pipe, folder, identity, checkpoint)
        (dest / 'actions.npy').symlink_to(Path('router') / 'actions.npy')
        return result
    return corrected


def fixture():
    from tempfile import TemporaryDirectory

    plan = read(development.LOCK)
    approved = checked()
    with TemporaryDirectory(dir=HERE) as temp:
        for i, (key, entry) in enumerate(approved['retained'].items()):
            case, _ = key.rsplit('/', 1)
            row = plan['records'][case]
            actual = recover_receipt(entry, Path(temp) / str(i) / 'router', row['case'], sha(development.LOCK))
            assert actual['success'] == read(Path(entry['receipt']))['success']
    print('Both terminal candidate receipts, exact seeds and action arrays independently verified.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'fixture', 'run'))
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'fixture':
        fixture()
    else:
        with patch.object(development.base, 'run_arm', route_directory(checked())):
            development.run(args.slot)
