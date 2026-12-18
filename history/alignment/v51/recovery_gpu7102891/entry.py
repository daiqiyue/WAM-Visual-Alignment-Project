"""Retry a verified zero-update GPU allocation failure, without changing math."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from v33.common import ROOT,BASE as UNUSED_BASE,digest,now,sha,write

BASE=ROOT/'alignment/v51'
RECOVERY=Path(__file__).resolve().parent


def plan():
    value=json.loads((RECOVERY/'plan.json').read_text())
    assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value


def location(target):
    assert target in [5000,10000,15000,20000]
    return BASE/'outputs'/f'dinov3_full{target}_attempt1/warm_theia/seed0'


def main():
    command=sys.argv.pop(1);identity=plan()
    training=importlib.import_module('v51.main_train')
    training.location=location
    if command=='audit':
        import os
        status=json.loads((BASE/'outputs/dinov3_full5000_attempt0/warm_theia/seed0/status.json').read_text())
        assert status['status']=='failed' and status['updates_completed']==0
        assert 'CUDA-capable device(s) is/are busy or unavailable' in status['error']
        assert not (BASE/'outputs/dinov3_full5000_attempt0/warm_theia/seed0/latest.pt').exists()
        raw=subprocess.check_output(['sacct','-j','7102891','-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
        row=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]=='7102891')
        assert row[1:3]==['FAILED','1:0'] and int(row[3])==148
        assert all(not location(t).exists() for t in [5000,10000,15000,20000])
        scientific=training.execution_plan()
        assert scientific['identity_sha256']==identity['main_execution_plan_sha256']
        admission=json.loads((BASE/'main_admission.json').read_text())
        assert admission['status']=='admitted_independent_C0_main'
        assert admission['execution_plan_sha256']==scientific['identity_sha256']
        assert sha(BASE/'deployment_verified.json')==admission['deployment_proof_sha256']
        assert sha(ROOT/'alignment/v50/review512_v1/results/summary.json')==admission['qualification_review_sha256']
        from v34.submit_ready import EXCLUDED
        assert EXCLUDED==identity['excluded_nodes'] and 'compute-node' in EXCLUDED.split(',')
        write(RECOVERY/'audit_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
            recovery_plan_sha256=identity['identity_sha256'],scientific_plan_unchanged=True,
            original_failed_updates=0,failed_GPU_seconds=148,independent_C0_retry=True,
            original_failed_directory_preserved=True,new_rollouts=0))
    elif command=='train':
        assert json.loads((RECOVERY/'audit_completed.json').read_text())['status']=='completed'
        core_run=training.core.run
        def with_snapshot(args,mode):
            original=training.core.Runtime
            def factory(destination,actual_mode,seed):
                runtime=original(destination,actual_mode,seed)
                write(Path(destination)/'execution_recovery_plan.json',identity)
                for relative in identity['adapter_sources']:
                    target=Path(destination)/'source_snapshot_execution_recovery'/relative
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,target)
                return runtime
            training.core.Runtime=factory
            return core_run(args,mode)
        training.core.run=with_snapshot
        training.main()
    elif command=='verify':
        module=importlib.import_module('v51.verify_main');module.location=location
        module.main()
        # Preserve the strict original proof and add an execution-only sidecar.
        args=sys.argv;target=int(args[args.index('--target')+1])
        proof=BASE/f'main_endpoint_{target}_verified.json'
        assert json.loads(proof.read_text())['status']=='completed'
        write(RECOVERY/f'endpoint_{target}_execution_verified.json',dict(status='completed',utc=now(),
            scientific_proof_sha256=sha(proof),recovery_plan_sha256=identity['identity_sha256'],
            source_archive=str(location(target)/'source_snapshot_execution_recovery')))
    elif command=='finish':
        module=importlib.import_module('v51.finish_main')
        module.run=lambda name,*args:subprocess.check_call([str(ROOT/'phase1/envs/models/bin/python'),'-u','-m',
            'v51.recovery_gpu7102891.entry',name,*args])
        module.main()
    elif command=='prepare_evaluation':
        importlib.import_module('v51.prepare_evaluation').main()
        path=BASE/'evaluation_plan.json';value=json.loads(path.read_text())
        assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
        archived=BASE/'evaluation_plan_before_gpu_recovery_execution_binding.json';assert not archived.exists();path.rename(archived)
        value.pop('identity_sha256');value['execution_recovery_plan_sha256']=identity['identity_sha256']
        value['sources'].update(identity['sources'])
        value['sources']['alignment/v51/recovery_gpu7102891/plan.json']=sha(RECOVERY/'plan.json')
        value['identity_sha256']=digest(value);write(path,value)
    else:
        assert command in ['submit_evaluation','analyze_evaluation']
        importlib.import_module('v51.'+command).main()


if __name__=='__main__':main()
