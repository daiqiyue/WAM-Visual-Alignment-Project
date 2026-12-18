"""CPU source, data, checkpoint provenance and continuation-path admission."""
import json
import os
import ast
from pathlib import Path
import torch
from v33.common import ROOT,digest,now,sha,write
from v34 import safe_storage
from v6.data import Windows
from v39.runtime import ARMS
from v39.continue_train import location as source_location
from .train import BASE,continuation_plan,checkpoint,location

def main():
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    identity=continuation_plan();assert (BASE/'submission_complete.json').is_file();decision=json.loads((BASE/'decision_after20000.json').read_text())
    assert decision['curve_AI_viewed'] and not decision['own20k_OOD_outcomes_used']
    data,val=Windows('train'),Windows('validation');train={v['episode_index'] for v in data.episodes};validation={v['episode_index'] for v in val.episodes}
    assert len(train)==308 and len(validation)==71 and not train&validation
    regression=[]
    for arm in ARMS:
        proof=json.loads((ROOT/'alignment/v39'/f'{arm}_20000_continuation_verified.json').read_text())
        assert proof['status']=='completed' and proof['target']==20000 and proof['parameters_optimizer_RNG_exact']
        assert checkpoint(arm,20000)==source_location(arm,20000)/'step_20000_locked.pt'
        assert str(checkpoint(arm,20000))==proof['checkpoint']
        assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
        for target in [20016,30000,40000,50000]:
            start=20000 if target==20016 else target-10000
            assert start==20000 or checkpoint(arm,start).parent==location(arm,start)
            assert location(arm,target)!=source_location(arm,target)
            expected={start,target,*range((start//2500+1)*2500,target,2500)}
            assert expected==({20000,20016} if target==20016 else set(range(start,target+1,2500)))
            regression.append(dict(arm=arm,target=target,start=start,expected_validation_steps=sorted(expected)))
    for path in BASE.glob('*.py'):ast.parse(path.read_text())
    cases=json.loads((BASE/'case_protocol.json').read_text());assert len(cases['cases'])==40 and digest(cases['cases'])==cases['case_list_sha256']
    safe_storage.BASE=BASE;safe_storage.storage_check(identity['storage_forecast']['this_extension_reserve_bytes'])
    write(BASE/'preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=identity['identity_sha256'],
        paths_and_validation_schedules=regression,train_episodes=308,validation_episodes=71,case_list_sha256=cases['case_list_sha256'],
        new_training_updates=0,new_GPU_compute=0,new_policy_rollouts=0,source_checkpoint_hashes_rechecked=True))
    assert not torch.cuda.is_initialized()
if __name__=='__main__':main()
