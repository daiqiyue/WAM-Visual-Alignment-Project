"""Repeat both archived-action checks with verified instruction-to-bank identities."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import shadow as original
from ..later_grasp_gate import hold_loss_shadow as hold
from . import carry_check as carry


HERE = carry.HERE
LOCK = HERE / 'task_identity_recheck_lock.json'
MODES = {'carry': carry, 'hold': hold}
PROTOCOL = HERE / 'task_identity_recheck.md'


def freeze():
    panel = original.checked()
    names = read(Path(panel['mapping']))['instruction_map']
    mapped = {}
    for cid, record in panel['records'].items():
        path = Path(record['receipt'])
        assert sha(path) == record['digest']
        result = read(path)
        instruction = result['first']['instruction']
        benchmark_task = record['case']['task_index']
        clean_bank_task = names.get(instruction)
        assert clean_bank_task is not None or result['choice'] == 'native'
        mapped[cid] = dict(instruction=instruction, benchmark_task=benchmark_task,
                           clean_bank_task=clean_bank_task, actor=result['choice'],
                           shard=benchmark_task if clean_bank_task is None else clean_bank_task)
    files = (Path(__file__), PROTOCOL, HERE/'SHADOW_TASK_ID_CPU.sbatch', original.PLAN, Path(panel['mapping']),
             carry.LOCK, hold.LOCK, Path(carry.__file__), Path(hold.__file__))
    assert len(mapped) == 320
    write(LOCK, dict(sources={str(p): sha(p) for p in files}, mappings=mapped, plus_training_inputs=0,
                     new_policy_scores=0))
    print('Task identities', dict(Counter((r['benchmark_task'],r['clean_bank_task'])
                                          for r in mapped.values())), flush=True)


def checked():
    plan = read(LOCK)
    assert plan['plus_training_inputs'] == plan['new_policy_scores'] == 0 and len(plan['mappings']) == 320
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    return plan


def run(mode, task, out):
    plan, panel = checked(), original.checked()
    records = {}
    for cid, record in panel['records'].items():
        task_map = plan['mappings'][cid]
        assert task_map['benchmark_task'] == record['case']['task_index'] and task_map['actor'] == record['actor']
        records[cid] = dict(record, case=dict(record['case'], task_index=task_map['shard']))
    with patch.object(original, 'checked', return_value=dict(panel, records=records)):
        operation = carry.shadow if mode == 'carry' else hold.run
        operation(task, out)
    result = out/'verified.json'
    source = read(result)
    assert source['task'] == task and len(source['rows']) > 0
    assert {r['case'] for r in source['rows']} == {cid for cid, m in plan['mappings'].items() if m['shard'] == task}
    write(out/'identity_verified.json', dict(lock=sha(LOCK), underlying=sha(result), mode=mode, task=task))


def report():
    plan = checked()
    previous = {r['case']: bool(r['later_grasp']) for r in read(carry.BASE)['rows']}
    for mode, original_module in MODES.items():
        rows, files = [], {}
        for task in range(10):
            witness, = HERE.glob(f'task_id_{mode}_{task}_CPU_*/identity_verified.json')
            source = witness.with_name('verified.json')
            assert read(witness) == dict(lock=sha(LOCK), underlying=sha(source), mode=mode, task=task)
            detail = read(source)
            assert detail['lock'] == sha(original_module.LOCK)
            for row in detail['rows']:
                info = plan['mappings'][row['case']]
                assert info['shard'] == task
                rows.append(dict(row, **info, parent_success=previous[row['case']]))
            files.update({str(p): sha(p) for p in (source, witness)})
        assert sorted(r['case'] for r in rows) == sorted(previous)
        alarm = 'new_return' if mode == 'carry' else 'proposal'
        eligible = 'eligible_times' if mode == 'carry' else 'checked_through'
        proposals = [r for r in rows if r[alarm]]
        assert all(r['clean_bank_task'] is not None and r['actor']=='retrieval' for r in proposals)
        write(HERE/f'task_id_{mode}_verified.json', dict(lock=sha(LOCK), sources=files, rows=rows,
              proposals=proposals, eligible=sum(bool(r[eligible]) for r in rows),
              plus_training_inputs=0, new_policy_scores=0))
        print('Corrected archived checks', mode, len(proposals), Counter(r['parent_success'] for r in proposals),
              flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('freeze', 'run', 'report'))
    parser.add_argument('--mode', choices=tuple(MODES))
    parser.add_argument('--task', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.step == 'run':
        run(args.mode, args.task, args.out)
    else:
        {'freeze': freeze, 'report': report}[args.step]()
