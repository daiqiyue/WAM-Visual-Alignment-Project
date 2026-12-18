"""The original20-case verifier, different storage; preserve old failed outputs."""
import json
from pathlib import Path
from v33.common import ROOT,write,sha,now
import v87_clean_control.verify as original
BASE=ROOT/'alignment/v87_input_recovery'

def main():
    p=json.loads((BASE/'recovery_plan.json').read_text())
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    original.BASE=BASE/'recovered_evaluation';original.main()
    result=json.loads((original.BASE/'completed.json').read_text())
    assert result['status']=='completed_all20_GPU_CPU_verified' and result['plan_sha256']==p['scientific_plan_sha256']
    for row in result['results']:
        observation=json.loads((Path(row['metadata']).parent/'first_current_before_guard.json').read_text())
        assert all(observation['field_exact'].values()) and observation['original_guard_unchanged']
    write(BASE/'completed.json',dict(status='completed_recovered_all20_GPU_CPU_verified',utc=now(),
          result=str(original.BASE/'completed.json'),result_sha256=sha(original.BASE/'completed.json'),
          valid_trials=20,successes=result['successes'],original_failed_GPU_jobs=[7162520,7162521],
          original_failed_policy_actions=0,original_guards_preserved=True))

if __name__=='__main__':main()
