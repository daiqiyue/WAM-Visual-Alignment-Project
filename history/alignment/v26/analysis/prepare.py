"""Freeze CPU reporting inputs before covariance development outcomes exist."""
import ast
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from .gate import HERE,EV
from v26.common import ROOT,read,sha,digest
from v26.evaluation.revision2.common import source_gate as native_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules
    training,_,native=native_gate()
    sources={}
    for path in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if path.suffix=='.py':ast.parse(path.read_text(),str(path))
        else:subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    parent=ROOT/'alignment/v26/evaluation/revision2/evidence/source_plan.json'
    sources[str(parent.relative_to(ROOT))]=sha(parent)
    record=dict(state='locked_CPU_curves_and_all40_video_extraction_before_new_outcomes',
        CPU_preflight=os.environ['SLURM_JOB_ID'],created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],native_source_sha256=native['identity_sha256'],
        curves='All raw update records;20-window measured validation points; no interpolated measurements or checkpoint selection',
        distinct_auxiliary_metrics='Relative covariance objective and clean covariance energy; Memory MSE descriptive only',
        video_cases=40,models=['background_aug','uniform_memory','covariance_memory'],
        fixed_preaction_steps=[0,64,128,192,256,384],new_GPU_jobs=0,new_rollouts=0,
        actual_AI_review='Separate receipt only after actual viewing',human_reviews=0,
        formal_or_reserved=False,goal_achieved=False,sources=sources)
    record['identity_sha256']=digest(record)
    with (EV/'source_contract.json').open('x') as f:json.dump(record,f,indent=2)
    from .gate import source_gate
    assert source_gate()==record and 'torch' not in sys.modules
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
