"""Restore the smoke-tested bank loading while preserving the original panel lock."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .fresh_panel_plan import HERE, LOCK, checked_lock


AMENDMENT = HERE/'fresh_runtime_amendment.json'
LEGACY_JOBS = ('7582467','7582468','7582603','7582626')


def freeze():
    locked = checked_lock()
    assert not AMENDMENT.exists()
    prior = panel.checked_lock()
    templates = {c['case_id']:c['reference'] for c in prior['cases']}
    names = panel.read(Path(locked['instruction_map']))['instruction_map']
    by_benchmark_task = {}
    for case in locked['cases']:
        reference = templates[case['source_development_template_case']]
        dirname = Path(reference['metadata']).parent
        instruction = panel.read(dirname/'first_input.json')['instruction']
        lookup = names[instruction]
        key = str(case['task_index'])
        assert lookup == by_benchmark_task.setdefault(key,lookup)
    assert set(by_benchmark_task.values()) == set(range(10))
    assert all(int(key) != value for key,value in by_benchmark_task.items())
    # The old implementation could execute the native actor and route to native.
    # All uses of retrieval failed before producing their first policy action.
    old_receipts = legacy_receipts()
    # Bind the immutable failed-arm record rather than the appendable Slurm log.
    failure = HERE/'fresh_panel_run_7582468/confirm_clean_t01_i40/infrastructure_error.json'
    assert 'KeyError: 7' in panel.read(failure)['error']
    sources = (Path(__file__),HERE/'FRESH_PANEL_AMENDED.sbatch',HERE/'fresh_panel_run.py',
               HERE/'fresh_evaluation.py',failure)
    panel.write(AMENDMENT,dict(plan=panel.sha(LOCK),correction='load all ten banks keyed by instruction map',
        benchmark_to_bank=by_benchmark_task,sources={str(p):panel.sha(p) for p in sources},
        retained_legacy_receipts=old_receipts,legacy_jobs=LEGACY_JOBS))
    print('Runtime amendment locked',panel.sha(AMENDMENT),'retained',len(old_receipts),'independent native arms',flush=True)


def legacy_receipts():
    receipts = {}
    for job in LEGACY_JOBS:
        root = HERE/f'fresh_panel_run_{job}'
        for path in root.glob('*/*/verified.json'):
            row = panel.read(path)
            assert row['job'] == job and row['plan'] == panel.sha(LOCK)
            assert row['choice'] == 'native' and row['arm'] in ('native','router'),path
            receipts[str(path)] = panel.sha(path)
    return receipts


def check_amendment():
    amendment = panel.read(AMENDMENT)
    assert amendment['plan'] == panel.sha(LOCK)
    assert all(panel.sha(Path(path)) == digest for path,digest in amendment['sources'].items())
    assert legacy_receipts() == amendment['retained_legacy_receipts']
    return amendment


def run(shard):
    from . import fresh_panel_run as runtime

    check_amendment()

    class CorrectBanks(runtime.FreshPolicy):
        def __init__(self,ext,coeff,cameras,banks,names):
            assert set(names.values()) == set(range(10))
            # The frozen qualification loaded all banks in original training order.
            for task in sorted(set(range(10))-set(banks)):
                split,banks[task] = runtime.old.load(task)
                assert split['names'] == [m['name'] for m in coeff[str(task)]]
            super().__init__(ext,coeff,cameras,banks,names)
            job = runtime.old.live_allocation()['JobId']
            root = HERE/f'fresh_panel_run_{job}'
            panel.write(root/'runtime_amendment.json',dict(plan=panel.sha(LOCK),amendment=panel.sha(AMENDMENT),
                        job=job,banks=sorted(banks)))

    with patch.object(runtime,'FreshPolicy',CorrectBanks):
        runtime.run(shard)


def report(final):
    from . import fresh_panel_report

    amendment = check_amendment()
    runs = dict(amendment=panel.sha(AMENDMENT),legacy=amendment['retained_legacy_receipts'],active={})
    for root in HERE.glob('fresh_panel_run_*'):
        if root.name.removeprefix('fresh_panel_run_') in LEGACY_JOBS:
            continue
        paths = list(root.glob('*/*/verified.json'))
        if not paths:
            continue
        record = root/'runtime_amendment.json'
        trace = panel.read(record)
        assert trace['plan'] == amendment['plan'] and trace['amendment'] == runs['amendment']
        assert trace['banks'] == list(range(10)) and trace['job'] == root.name.removeprefix('fresh_panel_run_')
        runs['active'][str(record)] = panel.sha(record)
    fresh_panel_report.collect(final)
    if final:
        panel.write(HERE/'fresh_panel_results/runtime_audit.json',runs)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','run','report','final'))
    cli.add_argument('shard',type=int,choices=range(10),nargs='?')
    args = cli.parse_args()
    if args.command == 'freeze':
        freeze()
    elif args.command == 'run':
        assert args.shard is not None
        run(args.shard)
    else:
        report(args.command == 'final')
