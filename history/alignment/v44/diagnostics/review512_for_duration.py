"""Admit only the predeclared duration extension, preserve failed512 qualification."""
from pathlib import Path
import json
import os
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from v44.common import BASE,now,digest,sha,write
from v44.restore_contract_v2 import location


def main():
    torch.set_num_threads(1)
    plan=json.loads((BASE/'diagnostics/fit2048_execution_plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for path,expected in plan['sources'].items():assert sha(BASE.parents[1]/path)==expected,path
    rule=json.loads((BASE/'diagnostics/qualification_duration_decision_rule.json').read_text())
    assert rule['decision_made_before512_final_probe']
    folder=location('delta','smallfit512');s=json.loads((folder/'status.json').read_text())
    assert s['status']=='completed' and s['resume_test']['passed'] and s['inference_test']['exact_repeat']
    assert json.loads((folder/'all_state_restore.json').read_text())['optimizer_RNG_losses_exact']
    assert json.loads((folder/'inference_no_label_teacher.json').read_text())['teacher_never_called']
    endpoint=json.loads((folder/'locked_endpoint.json').read_text());locked=folder/'step_00512_locked.pt'
    assert sha(locked)==endpoint['sha256']
    a=torch.load(locked,map_location='cpu',weights_only=False);b=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
    assert a['step']==b['step']==512 and a['sources']==source_identity()
    for field in ['parameters','optimizer','rng','coverage','initialization','sources']:assert same_values(a[field],b[field]),field
    assert all(torch.isfinite(x).all() for x in a['parameters'].values())
    assert a['coverage']['unique_windows']==4 and len(a['coverage']['episodes'])==4
    points={kind:[json.loads((folder/f'{kind}_{step:05d}.json').read_text()) for step in [0,256,512]] for kind in ['train_probe','validation']}
    assert points['train_probe'][-1]['mean_delta_loss']>=points['train_probe'][-1]['mean_zero_change_loss']
    for kind,values in points.items():
        assert all(v['windows']==(4 if kind=='train_probe' else 20) for v in values)
        assert all([r['sample'] for r in v['samples']]==[r['sample'] for r in values[0]['samples']] for v in values)
        assert values[-1]['mean_delta_loss']<=.95*values[0]['mean_delta_loss']
        assert values[-1]['mean_delta_loss']<=.95*values[1]['mean_delta_loss']
    raw=subprocess.check_output(['sacct','-j','7088500,7088501','-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    states={p[0]:p[1:] for line in raw.splitlines() if (p:=line.split('|'))[0] in ['7088500','7088501']}
    assert states['7088500'][:2]==['COMPLETED','0:0'] and states['7088501'][:2]==['FAILED','1:0']
    error=(BASE/'logs/v2-verify_qualification-7088501.log').read_text()
    assert 'Did not beat the no-change target predictor' in error
    path=BASE/'fit2048_admission.json';assert not path.exists()
    write(path,dict(status='admitted_duration_only',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=plan['identity_sha256'],decision_rule_sha256=sha(BASE/'diagnostics/qualification_duration_decision_rule.json'),
        checkpoint=str(locked),checkpoint_sha256=endpoint['sha256'],source_failed_qualification=7088501,
        start=512,target=2048,new_updates=1536,trainable_tensors=len(a['parameters']),
        same_teacher_structure_LR_lossweight_data=True,original_null_gate_unchanged=True,main_training_not_admitted=True,
        actual_points={k:[{f:v[f] for f in ['mean_action_loss','mean_alignment_loss','mean_delta_loss','mean_zero_change_loss','windows','episodes']} for v in vv] for k,vv in points.items()},scheduler=states,
        interpretation='512stillfailsnull, but bothtrainandheldouttargets improve>5%insecondhalf. One durationonlyextension; not controlgain.'))


if __name__=='__main__':main()
