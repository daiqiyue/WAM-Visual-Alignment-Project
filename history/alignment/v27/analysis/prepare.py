import ast
import json
import os
from datetime import datetime,timezone
from .common import HERE,EV,ROOT,sha,digest,source_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training,_,source=source_gate();sources=dict(source['sources'])
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[ROOT/'alignment/v26/analysis/curves.py']:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    contract=dict(state='locked_readonly_full_action_reporting',CPU_job=os.environ['SLURM_JOB_ID'],created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],evaluation_source_sha256=source['identity_sha256'],
        validation_windows=20,validation_episodes=10,full142_report_separate=True,
        source_for_retained_coverage='Exactly5000 updates.jsonl rows, not data instrumentation after rolled-back restore probes',
        all_cases=40,settings=4,fixed_preaction_steps=[0,64,128,192,256,384],
        outcome_selection=False,AI_views=0,human_reviews=0,formal_or_reserved=False,sources=sources)
    contract['identity_sha256']=digest(contract)
    with (EV/'source_contract.json').open('x') as f:json.dump(contract,f,indent=2)
    print({k:v for k,v in contract.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
