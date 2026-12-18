"""CPU gate: lock actual completed checkpoints, then submit only old development."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    target=BASE/'evidence/control2000_plan.json';assert not target.exists()
    training=json.loads((BASE/'evidence/pilot2000_plan.json').read_text())
    for name,value in training['sources'].items():assert sha(ROOT/name)==value
    models=[]
    for mode in training['arms']:
        out=BASE/'outputs/full_data2000_attempt0'/mode/'seed0'
        state=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
        if not(state and state['status']=='completed' and state['updates_completed']==2000
               and state['resume_test']['passed'] and state['inference_test']['exact_repeat']):
            (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(dict(decision='not submitted',mode=mode,status=state),indent=2)+'\n')
            return
        source=(out/'latest.pt').resolve();locked=source.with_name('step_02000_control_locked.pt')
        assert not locked.exists();os.link(source,locked)
        alias=out/locked.name;alias.symlink_to(locked)
        models.append(dict(mode=mode,training_seed=0,step=2000,checkpoint=str(alias),shared_checkpoint=str(locked),sha256=sha(locked)))
    prior=json.loads((ROOT/'alignment/v7/evidence/control2000_plan.json').read_text())
    sources=dict(prior['sources'])
    sources.update({name:value for name,value in training['sources'].items()})
    for name in ['evaluate.py','analyze_control.py','prepare_evaluation.py',
                 'compare_reference.py','report_evaluation.sbatch']:
        sources[str((BASE/name).relative_to(ROOT))]=sha(BASE/name)
    plan=dict(models=models,cases=training['development_cases'],trials_per_model=40,
        max_new_rollouts=80,sources=sources,max_GPU_seconds=5400,
        role='old exposed development; not held-out protocol or full LIBERO-Plus',
        training_plan_sha256=training['identity_sha256'],valid_policy_failures_never_rerun=True,
        heldout_protocol_not_used='evidence/heldout_protocol.json')
    assert not any(c['spec'].get('init_state_id',0) in [7,8] for c in plan['cases'])
    plan['identity_sha256']=digest(plan);target.write_text(json.dumps(plan,indent=2)+'\n')
    reply=subprocess.run(['sbatch','--parsable',str(BASE/'evaluate.sbatch')],cwd=ROOT,capture_output=True,text=True,check=True)
    job=reply.stdout.strip().split(';')[0]
    record=dict(decision='submitted_not_completed',job_id=job,max_GPU_seconds=5400,new_rollouts_cap=80)
    (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(record,indent=2)+'\n')
    report=subprocess.run(['sbatch','--parsable','--dependency=afterany:'+job,str(BASE/'report_evaluation.sbatch')],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip().split(';')[0]
    record['CPU_summary_job']=report
    (BASE/'evidence/evaluation_gate.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))

if __name__=='__main__':main()
