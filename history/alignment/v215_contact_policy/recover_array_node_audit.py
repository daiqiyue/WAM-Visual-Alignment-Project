"""Reconcile the raw array-placeholder node field using the real batch step."""

import os
import subprocess
import sys
from unittest.mock import patch

from v33.common import now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe
from . import audit as original


def recover(array,failed):
    assert observe(failed)==("FAILED","1:0")
    plan = original.checked()
    out = original.BASE
    old_read = original.read
    launch = old_read(out/"submission.json")
    assert launch["train_array"]==array and launch["audit"]==failed
    raw = subprocess.check_output(["sacct","-j",array,"-n","-P",
                                   "-o","JobIDRaw,JobID,State,ExitCode,NodeList"],text=True)
    fields = {}
    for line in raw.splitlines():
        job,key,state,code,node = line.split("|")
        assert key not in fields
        fields[key] = (job,state,code,node)
    reconciled,records = {},{}
    for index,arm in enumerate(original.ARMS):
        tag = f"{array}_{index}"
        job,state,code,node = fields[tag]
        assert (state,code)==("COMPLETED","0:0")
        assert fields[tag+".batch"]==(job+".batch","COMPLETED","0:0",node)
        assert fields[tag+".extern"]==(job+".extern","COMPLETED","0:0",node)
        path = out/f"GPU_{job}_{arm}"/"completed.json"
        receipt = old_read(path)
        assert (receipt["job"],receipt["arm"],receipt["plan"])==(job,arm,plan["identity_sha256"])
        if receipt["node"]!=node:
            # The placeholder raw job was looked up as an array parent.
            # Only allow substitution of the other arm's recorded node here.
            assert job==array and receipt["node"]==fields[f"{array}_{1-index}"][3]
            reconciled[path] = node
        records[arm] = dict(array_element=tag,raw_job=job,original_node=receipt["node"],
                            reconciled_node=node,receipt_sha256=sha(path))
    assert len(reconciled)==1

    def read(path):
        from pathlib import Path
        p = Path(path)
        value = old_read(p)
        return dict(value,node=reconciled[p]) if p in reconciled else value

    with patch.object(original,"read",read):
        original.audit(array)
    job = os.environ["SLURM_JOB_ID"]
    write(out/f"array_node_recovery_{job}.json",dict(
        utc=now(),audit=job,earlier_audit=failed,plan=plan["identity_sha256"],array=array,
        receipt_sha256=sha(out/"verified.json"),source_sha256=sha(__file__),
        original_receipts_preserved=True,scheduler_steps=raw.splitlines(),arm_nodes=records,
        model_updates=0,rollouts=0))


if __name__=="__main__":
    recover(*sys.argv[1:])
