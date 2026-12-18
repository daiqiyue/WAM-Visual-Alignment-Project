"""Check the physical action splice on previously verified real model outputs."""

from pathlib import Path
import json

import numpy as np

from v33.common import sha, write

from .commands import replace_gripper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'v459_instruction_matched_patch_retrieval/verified.json'


def run():
    audit = json.loads(SOURCE.read_text())
    assert len(audit['rows'])==80 and audit['held_clean_rows_exact']==20
    changed = {}
    for key,row in audit['rows'].items():
        native = np.asarray(row['blocks']['native'],dtype=np.float32)
        for arm in ('matched_patch','shifted_patch'):
            candidate = np.asarray(row['blocks'][arm],dtype=np.float32)
            result = replace_gripper(native,candidate)
            assert result[:,:6].tobytes()==native[:,:6].tobytes() and np.array_equal(result[:,6],candidate[:,6])
            assert not np.shares_memory(result,native)
            changed[f'{key}:{arm}'] = int((native[:,6]!=result[:,6]).sum())
    assert len(changed)==160 and sum(changed.values())>0
    receipt = ROOT/'splice_cpu_check.json'
    assert not receipt.exists()
    write(receipt,dict(source=str(SOURCE),source_sha256=sha(SOURCE),paths={str(f):sha(f) for f in (Path(__file__),ROOT/'commands.py')},
                       blocks=len(changed),changed_gripper_commands=sum(changed.values()),pose_bytes_changed=0,
                       new_rollouts=0,optimizer_updates=0))
    print('GRIPPER_SPLICE_REAL_ACTION_ARRAYS_VERIFIED',len(changed),sum(changed.values()),flush=True)


if __name__=='__main__':
    run()
