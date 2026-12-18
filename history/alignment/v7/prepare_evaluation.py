"""Submit the predeclared development list only after completed training checks."""
from pathlib import Path
import json,os,subprocess
from v6.prepare_control import sha,digest
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]

def main():
    target=BASE/'evidence/control2000_plan.json';assert not target.exists()
    training=json.loads((BASE/'evidence/pilot2000_plan.json').read_text())
    for name,value in training['sources'].items():assert sha(BASE/name)==value
    models=[]
    for mode in training['modes']:
        out=BASE/'outputs/full_data2000_attempt0'/mode/'seed0'
        state=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
        if not(state and state['status']=='completed' and state['updates_completed']==2000 and state['resume_test']['passed']):
            (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(dict(decision='not submitted',mode=mode,status=state),indent=2));return
        assert state['inference_test']['exact_repeat']
        source=(out/'latest.pt').resolve();locked=source.with_name('step_02000_control_locked.pt')
        assert not locked.exists();os.link(source,locked)
        alias=out/locked.name;alias.symlink_to(locked)
        models.append(dict(mode=mode,training_seed=0,step=2000,checkpoint=str(alias),shared_checkpoint=str(locked),sha256=sha(locked)))
    old=json.loads((ROOT/'alignment/v6/evidence/closedloop_plan.json').read_text())
    sources={k:v for k,v in old['sources'].items() if k!='alignment/v6/evaluate_control.py'}
    sources.update({'alignment/v7/'+n:sha(BASE/n) for n in ['runtime.py','readout.py','train.py','pilot.py','evaluate.py']})
    plan=dict(models=models,cases=training['evaluation_cases'],trials_per_model=40,max_new_rollouts=120,
              sources=sources,max_GPU_seconds=14400,role='old exposed development; not formal/full LIBERO-Plus',
              training_plan_sha256=training['identity_sha256'],valid_policy_failures_never_rerun=True)
    plan['identity_sha256']=digest(plan);target.write_text(json.dumps(plan,indent=2)+'\n')
    job=subprocess.run(['sbatch','--parsable',str(BASE/'evaluate.sbatch')],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip().split(';')[0]
    (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(dict(decision='submitted; not completed',job_id=job),indent=2)+'\n')
    report=subprocess.run(['sbatch','--parsable','--dependency=afterany:'+job,
                          str(BASE/'report_evaluation.sbatch')],cwd=ROOT,check=True,
                          capture_output=True,text=True).stdout.strip().split(';')[0]
    (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(dict(
        decision='submitted; not completed',job_id=job,CPU_summary_job=report),indent=2)+'\n')
    print(job)

if __name__=='__main__':main()
