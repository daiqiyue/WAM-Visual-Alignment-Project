"""Lock all existing8 and fixed5000 Covariance source before its outcomes."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone
from v26.common import ROOT,read,sha,digest,checked
from v26.evaluation.revision2.common import source_gate
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules
    original=ROOT/'alignment/v25/cross_method_review/evidence/plan.json';parent=checked(original)
    training,_,evaluation=source_gate();settings=list(parent['settings'])
    settings += [dict(name='domain_adversarial_decay',label='DANN decay',source_setting='domain_adversarial_decay',summary='alignment/v25/decay1x/evaluation/evidence/summary.json',by_case='alignment/v25/decay1x/evaluation/evidence/by_case.csv'),
                 dict(name='covariance_memory',label='Relative covariance',source_setting='covariance_memory',summary='alignment/v26/evaluation/revision2/evidence/summary.json',by_case='alignment/v26/evaluation/revision2/evidence/by_case.csv')]
    sources=dict(parent['sources']);sources[str(original.relative_to(ROOT))]=sha(original)
    for spec in settings[:8]:
        summary=read(ROOT/spec['summary']);completed(summary['CPU_job'])
        assert summary['valid_infrastructure_errors']==0
        for field in ['summary','by_case']:sources[spec[field]]=sha(ROOT/spec[field])
    for path in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if path.suffix=='.py':ast.parse(path.read_text(),str(path))
        else:subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    sourcepath=ROOT/'alignment/v26/evaluation/revision2/evidence/source_plan.json';sources[str(sourcepath.relative_to(ROOT))]=sha(sourcepath)
    plan=dict(state='locked_all8_completed_and_all9_after_covariance_admission',CPU_preflight=os.environ['SLURM_JOB_ID'],created_UTC=datetime.now(timezone.utc).isoformat(),
        parent_seven_plan_sha256=parent['identity_sha256'],settings=settings,case_mapping=parent['case_mapping'],
        covariance_training_plan_sha256=training['identity_sha256'],covariance_evaluation_source_sha256=evaluation['identity_sha256'],
        phases=['completed8','all9'],cases=40,completed8_records=320,all9_records=360,
        all_cases_unfiltered=True,independent_training_seed=0,physical_task_init_groups=10,
        new_rollouts=0,new_GPU_jobs=0,new_updates=0,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (EV/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
    assert checked(EV/'plan.json')==plan and 'torch' not in sys.modules
    print({k:v for k,v in plan.items() if k not in ['settings','sources']},flush=True)


if __name__=='__main__':main()
