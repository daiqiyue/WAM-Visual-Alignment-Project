"""Resume disjoint cases under the frozen independent confirmation contract."""

from argparse import ArgumentParser
import os
from unittest.mock import patch

from ..camera_geometry_gate.qualify import sha, write
from . import confirm


def resume(task, selection, first_case):
    plan = confirm.checked()
    task_cases = sorted(cid for cid,r in plan['records'].items() if r['case']['task_index'] == task)
    assert task_cases[0] == first_case
    assert len(task_cases) == (15 if task == 7 else 16)
    keep = task_cases[:1] if selection == 'first' else task_cases[1:]
    restricted = dict(plan,records={cid:plan['records'][cid] for cid in keep})
    with patch.object(confirm,'checked',return_value=restricted):
        confirm.run(task)
    out = confirm.RUNS/f"GPU_{os.environ['SLURM_JOB_ID']}"
    write(out/'recovery_scope.json',dict(lock=sha(confirm.LOCK),task=task,selection=selection,cases=keep))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task',type=int,choices=range(10))
    parser.add_argument('selection',choices=('first','rest'))
    parser.add_argument('first_case')
    args = parser.parse_args()
    resume(args.task,args.selection,args.first_case)
