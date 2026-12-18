"""Resolve original and retry Slurm records, then invoke the frozen content audit."""

import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from v33.common import now, sha, write

from . import audit
from .masks import BASE, read


def accounting(array, requested):
    text = subprocess.check_output(
        ['sacct', '-X', '-j', array, '-n', '-P', '-o', 'JobIDRaw,JobID,State,ExitCode,NodeList'], text=True
    )
    rows = {}
    for line in text.splitlines():
        raw, label, status, code, node = line.split('|')
        parent, _, task = label.partition('_')
        if parent != array or not task.isdecimal() or int(task) not in requested:
            continue
        assert raw.isdecimal() and int(task) not in rows
        rows[int(task)] = dict(raw_job=raw, array_label=label, status=status, exit_code=code, node=node)
    assert rows.keys() == requested, (array, requested, rows)
    return rows


def main(original, replacements):
    assert original.isdecimal()
    rows = accounting(original, set(range(10)))
    selected = rows.copy()
    for descriptor in replacements:
        task, retry = descriptor.split('=')
        assert task.isdecimal() and retry.isdecimal() and retry != original
        task = int(task)
        assert selected[task] is rows[task] and rows[task]['status'] in ('FAILED', 'NODE_FAIL', 'TIMEOUT')
        selected[task] = accounting(retry, {task})[task]
    assert all(row['status'] == 'COMPLETED' and row['exit_code'] == '0:0' and
               re.fullmatch(r'atl1-[0-9-]+', row['node']) for row in selected.values()), selected
    exclusions = {}
    for task, row in selected.items():
        if row is rows[task]:
            continue
        folder = BASE / f"GPU_{row['raw_job']}_t{task:02d}"
        recovery = read(folder / 'recovery_coverage.json')
        assert recovery['completed_sha256'] == sha(folder / 'completed.json')
        assert recovery['job'] == row['raw_job'] and recovery['task'] == task
        failures = recovery['replay_endpoint_failures']
        failed_ids = {item['episode'] for item in failures}
        assert len(failed_ids) == len(failures) == recovery['attempted'] - recovery['replay_valid']
        completed = read(folder / 'completed.json')
        assert not failed_ids & {item['episode'] for item in completed['rows']}
        assert all(item['accepted_masks'] == 0 and item['failed_checks_retained'] for item in failures)
        exclusions[task] = failures
    write(BASE/'recovery_accounting.json', dict(utc=now(), original=rows, selected=selected,
                                             assignments=replacements, endpoint_exclusions=exclusions, initial_dataset_unchanged=True))
    # The frozen audit expects one scheduler array. Supply only the resolved job
    # IDs and nodes; all labels, reference hashes and numeric assertions are unchanged.
    resolved = '\n'.join(f"{row['raw_job']}|{original}_{task}|COMPLETED|0:0|{row['node']}"
                         for task, row in sorted(selected.items()))
    with patch.object(audit, 'subprocess', SimpleNamespace(check_output=lambda *args, **kwargs: resolved)):
        audit.main(original)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
