"""Count failed infrastructure and reset probes separately from successful jobs."""
import json
from pathlib import Path
import subprocess
from v33.common import now,write

BASE=Path(__file__).resolve().parent
EVAL=BASE.parent/'v80_native7500_evaluation'
def main():
    assert json.loads((EVAL/'evaluation_completed.json').read_text())['new_valid_rollouts']==420
    jobs=json.loads((EVAL/'jobs.json').read_text());ledger={}
    for key,value in jobs.items():
        ledger[str(value['job'])]=dict(kind='successful_'+key,expected_success=True)
        for old in value.get('prior_attempts',[]):ledger[str(old['job'])]=dict(kind='failed_infrastructure_'+key,expected_success=False)
    diagnostic=BASE/'badnode_probe_submission.json'
    if diagnostic.exists():ledger[str(json.loads(diagnostic.read_text())['GPU_job'])]=dict(kind='reset_diagnostic_zero_policy_actions',expected_success=False)
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(ledger),'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    for s in raw.splitlines():
        r=s.split('|')
        if r[0] not in ledger:continue
        if ledger[r[0]]['expected_success']:assert r[1:3]==['COMPLETED','0:0']
        live=r[1] in ('RUNNING','PENDING','CONFIGURING','COMPLETING','SUSPENDED')
        ledger[r[0]].update(state=r[1],exit_code=r[2],GPU_seconds=None if live else int(r[3]),
            provisional_elapsed_seconds=int(r[3]) if live and r[1]!='PENDING' else None,allocation=r[4])
    assert all('GPU_seconds' in x for x in ledger.values())
    all_terminal=all(x['GPU_seconds'] is not None for x in ledger.values())
    write(BASE/'final_cost_audit.json',dict(status='completed_CPU_accounting' if all_terminal else 'provisional_diagnostic_cost_only',utc=now(),jobs=ledger,
        successful_GPU_seconds=sum(x['GPU_seconds'] for x in ledger.values() if x['expected_success']),
        completed_infrastructure_and_probe_GPU_seconds=sum(x['GPU_seconds'] for x in ledger.values() if not x['expected_success'] and x['GPU_seconds'] is not None),
        total_GPU_seconds=sum(x['GPU_seconds'] for x in ledger.values()) if all_terminal else None,new_rollouts=0,new_training_updates=0,
        scope='v80 deployments+60clean+360OOD including failed7159498 and resetdiagnostics; excludes v72training/v74-v78diagnostics; active probe elapsed is provisional if not terminal'))
if __name__=='__main__':main()
