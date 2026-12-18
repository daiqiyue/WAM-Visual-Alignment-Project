"""Unchanged frozen probe, legacy-reference hardware and separate output namespace."""
import argparse,json,shutil,os
from pathlib import Path
from v33.common import ROOT,SHARED,sha,digest,write,now

BASE=Path(__file__).resolve().parent

def setup():
    p=json.loads((BASE/'execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    original=ROOT/'alignment/v73_native_evaluation/probe16_plan.json'
    assert sha(original)==p['original_probe_plan_file_sha256']
    import v73_native_evaluation.common as common
    common.ASSETS=SHARED/'assets/cosmos_visual_alignment/v73_native_evaluation/resource_h100_v2'
    old=ROOT/'alignment/v73_native_evaluation/renderer_clean/diagnostic_plan.json'
    new=BASE/'renderer_clean/diagnostic_plan.json';new.parent.mkdir(parents=True,exist_ok=True)
    if new.exists():assert sha(new)==sha(old)
    else:shutil.copyfile(old,new)
    return p

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    p=setup()
    if args.verify:
        from v73_native_evaluation import verify_probe
        verify_probe.BASE=BASE;verify_probe.main()
    else:
        import torch
        cpu=[s.strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')][:1]
        assert 'H100' in torch.cuda.get_device_name() and '8462' in str(cpu)
        write(BASE/'actual_resource.json',dict(utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],CUDA_name=torch.cuda.get_device_name(),CPU_model=cpu,
            resource_plan_sha256=p['identity_sha256'],source_probe_plan_file_sha256=p['original_probe_plan_file_sha256'],
            model_teacher_action_and_reset_code_unchanged=True,no_tolerance_relaxation=True))
        from v73_native_evaluation import deployment
        deployment.BASE=BASE
        import sys
        sys.argv=[sys.argv[0],'--probe16'];deployment.main()
if __name__=='__main__':main()
