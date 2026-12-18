"""CPU-only terminal-state/source admission of the actual16-step deployment probe."""
import json,subprocess
from .common import BASE,ARMS,binding,sha,write,now

def main():
    p=binding('probe16_plan.json');j=json.loads((BASE/'probe16_completed.json').read_text());job=str(j['GPU_job'])
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    row=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==job);assert row[1:3]==['COMPLETED','0:0'],raw
    assert j['status']=='completed' and j['plan_sha256']==p['identity_sha256'] and not j['admits_20k_evaluation']
    capture=json.loads((BASE/'renderer_clean/capture_completed.json').read_text())
    assert capture['status']=='completed' and len(capture['cases'])==10 and all(r['passed'] and r['policy_actions']==0 for r in capture['cases'])
    for arm in ARMS:
        actual=j['arms'][arm];expected=p['models'][arm]
        assert actual['checkpoint_sha256']==sha(expected['checkpoint'])==expected['sha256']
        assert actual['checkpoint_step']==16 and actual['contract']['strict_restored_FP32_trainable_tensors']==336
        assert actual['physical_actions_exact_repeat'] and actual['counter_cache_RNG_reset'] and actual['all_action_weights_unchanged']
        assert actual['contract']['all_teacher_objects_absent'] and actual['contract']['loss_readout_removed']
        assert not actual['contract']['metadata_exceptions']
    write(BASE/'probe16_verified.json',dict(status='completed',utc=now(),GPU_job=int(job),allocated_GPU_seconds=int(row[3]),allocation=row[4],
        renderer_clean_starts_exact=10,three_models_strictly_restored=True,teacher_readout_absent=True,
        native_actions_IPC_reset_verified=True,new_training_updates=0,new_rollouts=0,admits_20k_evaluation=False))
    print('Actual GPU16-step deployment probe and10 zero-action rendering checks verified',flush=True)
if __name__=='__main__':main()
