"""Validate all20 outcomes and preserve policy failures separately from infra."""
import csv,json
from pathlib import Path
from v33.common import ROOT,write,now
from v80_native7500_evaluation.evaluate import validate_result
BASE=ROOT/'alignment/v87_clean_control'

def main():
    p=json.loads((BASE/'plan.json').read_text());rows=[]
    for shard in [0,1]:
        state=json.loads((BASE/'evaluation'/('shard'+str(shard))/'status.json').read_text())
        assert state['status']=='completed' and state['completed_trials']==10 and state['plan_sha256']==p['identity_sha256']
        for r in state['results']:
            case=next(c for c in p['cases'] if c['case_id']==r['case_id']);dest=Path(r['metadata']).parent
            actual=json.loads(Path(r['metadata']).read_text());validate_result(dest,actual,case,p['model'],p)
            rows.append(dict(case_id=case['case_id'],task_index=case['task_index'],success=actual['success'],steps=actual['steps'],
                             metadata=str(r['metadata']),video=str(next(dest.glob('*.mp4'),'')),checkpoint_sha256=p['model']['sha256'],source='v87 clean development'))
    assert len(rows)==20 and len({r['case_id'] for r in rows})==20
    out=Path(p['summary_directory']);out.mkdir(parents=True,exist_ok=False)
    with (out/'rollouts.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status='completed_all20_GPU_CPU_verified',utc=now(),plan_sha256=p['identity_sha256'],model=p['model'],
                successes=sum(r['success'] for r in rows),trials=20,results=rows,new_OOD_rollouts=0,new_training_updates=0,
                scope='Previously exposed20-case clean LIBERO10 development, ten tasks/two initializations; not full benchmark',summary_directory=str(out))
    write(out/'completed.json',result);write(BASE/'completed.json',result)
    print(json.dumps({k:result[k] for k in ['status','successes','trials','new_OOD_rollouts']}),flush=True)

if __name__=='__main__':main()
