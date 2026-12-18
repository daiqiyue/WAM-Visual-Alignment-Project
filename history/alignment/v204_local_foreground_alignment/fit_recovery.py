"""Use a new clean validation worker with the original completed train worker."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from v33.common import now, write
from . import fit


def read_task(array, task):
    command = ['sacct','-X','-j',array,'-n','-P','-o','JobIDRaw,JobID,State,ExitCode,NodeList']
    label = f'{array}_{task}'
    rows = [line.split('|') for line in subprocess.check_output(command,text=True).splitlines()]
    raw, actual, state, code, node = next(row for row in rows if row[1]==label)
    assert raw.isdecimal() and actual==label and node
    return raw,state,code,node


def main(original,retry):
    assert original.isdecimal() and retry.isdecimal() and original!=retry
    train=read_task(original,0)
    failed=read_task(original,1)
    validation=read_task(retry,1)
    assert train[1:3]==validation[1:3]==('COMPLETED','0:0') and failed[1]=='FAILED'
    write(fit.BASE/'recovery_accounting.json',dict(utc=now(),training=train,first_validation_failed=failed,
                                           validation=validation,different_allocation=True,case_plan_unchanged=True))
    lines = '\n'.join(f'{raw}|{original}_{i}|{state}|{code}|{node}'
                      for i,(raw,state,code,node) in enumerate((train,validation)))
    with patch.object(fit,'subprocess',SimpleNamespace(check_output=lambda *args,**kx: lines)):
        fit.run(original)


if __name__ == '__main__':
    main(*sys.argv[1:])
