from v33.common import ROOT,SHARED,now,write
from v48.batch_adapter_v3 import install
BASE=ROOT/'alignment/v48/layout_v3'

def main():
    install()
    from v48 import probe
    probe.BASE=BASE;probe.OUTPUT=SHARED/'assets/cosmos_visual_alignment/v48_relative_depth_probe/layout_v3'
    try:probe.main()
    except Exception:
        import traceback,os
        write(BASE/'failure.json',dict(status='failed_probe_notpolicyfailure',utc=now(),error=traceback.format_exc(),GPU_job=os.environ.get('SLURM_JOB_ID'),new_training_updates=0,new_policy_rollouts=0));raise
if __name__=='__main__':main()
