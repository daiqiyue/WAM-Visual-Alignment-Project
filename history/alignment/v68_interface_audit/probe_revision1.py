"""Repair only the audit helper's tuple contract; original attempt is retained."""
import json
import traceback
import numpy as np
from . import probe
from .prepare import ROOT,BASE,sha,write

ORIGINAL_PHYSICAL=probe.physical


def physical(runtime,normalized):
    output=ORIGINAL_PHYSICAL(runtime,normalized)
    norm=normalized[0,:,:7].float().cpu().numpy()
    norm=np.clip(norm,-1,1);norm[:,6]=np.where(norm[:,6]<.5,0,1)
    return output,norm


def install():
    probe.physical=physical


def main():
    recovery=json.loads((BASE/'recovery_plan_revision1.json').read_text())
    for path,expected in recovery['sources'].items():assert sha(ROOT/path)==expected,path
    install()
    try:probe.main()
    except Exception:
        write(BASE/'GPU_failed_revision1.json',dict(status='failed',traceback=traceback.format_exc(),new_updates=0,new_rollouts=0))
        raise


if __name__=='__main__':main()
