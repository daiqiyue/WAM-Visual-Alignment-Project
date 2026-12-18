"""Parent has no GL context and invokes two fresh replay processes."""
import argparse
import datetime
import os
import subprocess
import sys
import traceback
from .common import HERE,gate,read


def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');args=p.parse_args()
    plan=gate()
    if args.check_only:print('Source and CPU fixture admitted; robot replay and canonical rendering NOT YET qualified');return
    assert os.environ.get('SLURM_JOB_ID')
    path=HERE/'outputs/status.json';assert not path.exists()
    status=dict(state='running',GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        completed_passes=[],policy_models_loaded=0,new_policy_inference_calls=0,new_independent_policy_rollouts=0)
    def write():path.write_text(__import__('json').dumps(status,indent=2)+'\n')
    write()
    try:
        for name in plan['passes']:
            subprocess.run([sys.executable,'-u','-m','v24.replay_clean_qualification5.worker','--pass-name',name],check=True)
            proof=read(HERE/'outputs'/name/'result.json')
            assert proof['state']=='completed_recorded_action_replay'
            status['completed_passes'].append(name);write()
        gate();status['state']='GPU_replays_complete_CPU_qualification_pending'
    except Exception:
        status.update(state='failed_qualification',error=traceback.format_exc());raise
    finally:
        status['updated_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat();write()


if __name__=='__main__':main()
