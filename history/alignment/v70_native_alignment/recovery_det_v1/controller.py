"""Only a verified original CUDA grid backward failure admits a recovery GPU."""
import json,os,subprocess,time
from pathlib import Path


def main():
    base=Path(__file__).resolve().parent.parent;own=base/'recovery_det_v1';root=base.parents[1]
    if (base/'readout_completed.json').exists():
        (own/'controller_status.json').write_text(json.dumps(dict(status='original_completed_no_repair_needed',CPU_job=os.environ['SLURM_JOB_ID']),indent=2)+'\n');return
    failure=base/'readout_failed.json'
    for _ in range(3):
        if failure.exists():break
        time.sleep(5)
    d=json.loads(failure.read_text()) if failure.exists() else {}
    artifact=Path('/path/to/shared/assets/cosmos_visual_alignment/v70_native_alignment/teacher_readout_ridge.pt')
    if 'grid_sampler' not in d.get('traceback','') or not artifact.exists():
        (own/'controller_status.json').write_text(json.dumps(dict(status='needs_diagnosis_no_GPU_submitted',original_error=d),indent=2)+'\n');return
    p=json.loads((own/'execution_plan.json').read_text());excluded=p['excluded_GPU_nodes'];excluded=excluded if isinstance(excluded,str) else ','.join(excluded)
    receipt=subprocess.check_output(['sbatch','--parsable','--exclude='+excluded,str(own/'recover.sbatch')],text=True,cwd=root).strip()
    (own/'jobs.json').write_text(json.dumps(dict(controller_CPU=int(os.environ['SLURM_JOB_ID']),recovery_GPU=int(receipt.split(';')[0])),indent=2)+'\n')
    (own/'controller_status.json').write_text(json.dumps(dict(status='actual_grid_backward_failure_recovery_submitted',original_fit_reused=True,no_projector_refit=True,no_policy_updates=True),indent=2)+'\n')


if __name__=='__main__':main()
