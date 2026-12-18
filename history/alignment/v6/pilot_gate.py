"""One-shot Slurm dependency gate: measured head fitting before a bounded pilot."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
from .refresh_report import main as refresh

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]

def main():
    record=BASE/'evidence/pilot_gate.json'
    assert not record.exists(),'One-shot gate already ran; do not duplicate submissions'
    modes=['multilayer_baseline','agra_dinov2','agra_theia']
    heads=[]
    for mode in modes:
        out=BASE/'outputs/smoke64_attempt0'/mode/'seed0'
        status=json.loads((out/'status.json').read_text())
        assert status['status']=='completed' and status['resume_test']['passed']
        heads.append(json.loads((out/'initialization.json').read_text())['initial_action_and_bridge_sha256'])
        protocol=json.loads((out/'protocol.json').read_text())
        assert all(hashlib.sha256((BASE/name).read_bytes()).hexdigest()==sha for name,sha in protocol['source_identity'].items())
    assert len(set(heads))==1
    out=BASE/'outputs/fit512_attempt0/multilayer_baseline/seed0'
    status=json.loads((out/'status.json').read_text())
    if status['status']!='completed':
        result=dict(created_UTC=datetime.now(timezone.utc).isoformat(),decision='not_run',
                    reason='Capacity check did not finish successfully; no full-data pilot submitted',
                    observed_status=status)
        record.write_text(json.dumps(result,indent=2)+'\n');refresh();print(json.dumps(result,indent=2),flush=True)
        return
    assert status['status']=='completed' and status['updates_completed']==512 and status['resume_test']['passed']
    probe=status['small_fit'];ratio=probe['final']/probe['initial']
    result=dict(created_UTC=datetime.now(timezone.utc).isoformat(),head_initialization_sha256=heads[0],
                fixed_four_window_fit=probe,ratio=ratio,predeclared_capacity_threshold=.5,
                capacity_is_not_convergence=True,formal_scores_used=False,
                GPU_seconds_requested_upper_bound=2400+1200+3600)
    if ratio>.5:
        result.update(decision='not_run',reason='Insufficient small-window head fitting; diagnose optimization before a full-data teacher comparison')
    else:
        command=['sbatch','--parsable','--time=01:00:00','--job-name=v6-full-data-pilot',
                 'alignment/v6/run.sbatch','--modes',*modes,'--label','full_data500_attempt0','--updates','500']
        job=subprocess.run(command,cwd=ROOT,check=True,text=True,capture_output=True).stdout.strip()
        result.update(decision='submitted_not_completed',job_id=job,command=command,
                      starts='every method independently from C0 video and the same fresh head, NOT from the fitting checkpoint',
                      planned_episodes=308,planned_windows=500,validation_windows=20,training_seed=0)
    record.write_text(json.dumps(result,indent=2)+'\n')
    refresh()
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
