"""Two fresh, unchanged-environment zero-policy processes on allocated hardware.

Reuse the existing observer and strict reset unchanged. Add read-only kinematic
state capture; do not repeat the old hashseed experiment or relax any check.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from policy_reference_alignment.common import BASE,ROOT,read,write,sha,digest

HERE=Path(__file__).resolve().parent
OLD=ROOT/'alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829'
DATA_FIELDS=('body_xpos','body_xquat','geom_xpos','geom_xmat','cam_xpos','cam_xmat',
             'light_xpos','light_xdir','mocap_pos','mocap_quat','qacc_warmstart','ctrl')


def prepare():
    assert not (HERE/'plan.json').exists()
    files=[Path(__file__),HERE/'GPU.sbatch',OLD/'probe.py',
        ROOT/'alignment/v94_parallel_predictive_evaluation/reset_probe.py',
        BASE/'evaluations/reference_control/development/plan.json',
        BASE/'evaluations/reference_and_KV/development/plan.json',
        BASE/'evaluations/reference_control/development/shard0/GPU_7292022/reset/completed.json',
        BASE/'evaluations/reference_and_KV/development/shard0/GPU_7292023/status.json',
        OLD/'GPU_7283401/a/captured_scenes.json']
    p=dict(utc=datetime.now(timezone.utc).isoformat(),processes=['a','b'],
        environment_variations=[],changed_PYTHONHASHSEED=False,maximum_canonical_resets=8,
        observations='On01218: actual physical GPU5 failed in7291500 and7292023; GPU2 passed in7292022, earlierGPU1/2/4 passed. Correlation only, not a proven device cause; Slurm chooses this diagnostic allocation.',
        protocol_sha256=read(BASE/'development_contract.json')['protocol_sha256'],
        scope='Two identical inherited environments; original strict reset and observer, plus read-only derived kinematic arrays. No policy, weight loading/staging, scoring, training or physics/renderer changes.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in files})
    p['identity_sha256']=digest(p);write(HERE/'plan.json',p)


def checked():
    p=read(HERE/'plan.json');assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==h for name,h in p['sources'].items());return p


def child(label):
    checked()
    import numpy as np
    from v94_parallel_predictive_evaluation import reset_probe
    from native_kv_weight_followup.renderer_reset_diagnosis_7282829 import probe
    probe.HERE=HERE
    saved=np.savez_compressed;extras=[]
    def observe(path,*args,**kwargs):
        result=saved(path,*args,**kwargs)
        frame=inspect.currentframe().f_back
        while frame is not None and frame.f_code is not reset_probe.run.__code__:frame=frame.f_back
        if frame is None:return result
        env=frame.f_locals['env'];fields={}
        for name in DATA_FIELDS:
            try:
                a=np.asarray(getattr(env.sim.data,name));assert not a.dtype.hasobject
                record=dict(dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
                if a.nbytes<=8192:record['values']=a.tolist()
                fields[name]=record
            except (AttributeError,TypeError,ValueError) as error:fields[name]=dict(unavailable=str(error))
        extras.append(dict(case_id=frame.f_locals['cid'],repeat=frame.f_locals['repeat'],data=fields))
        destination=HERE/('GPU_'+os.environ['SLURM_JOB_ID'])/label/'extra_kinematic_state.json'
        write(destination,extras)
        return result
    with patch.object(np,'savez_compressed',observe),patch.object(sys,'argv',[str(OLD/'probe.py'),'--label',label]):probe.main()


def parent():
    p=checked();job=os.environ['SLURM_JOB_ID'];assert job.isdecimal()
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    allocation=live_allocation();out=HERE/('GPU_'+job);out.mkdir()
    (out/'wrapper_at_execution.py').write_bytes(Path(__file__).read_bytes())
    device=os.environ.get('SLURM_JOB_GPUS','')
    assert device and ',' not in device
    info=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,driver_version,vbios_version',
        '--format=csv,noheader','--id='+device],text=True,capture_output=True)
    write(out/'assigned_device_readonly.json',dict(SLURM_JOB_GPUS=device,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        returncode=info.returncode,stdout=info.stdout,stderr=info.stderr))
    results=[]
    for label in p['processes']:
        command=[sys.executable,'-B','-u','-m','policy_reference_alignment.renderer_diag_gpu5.diagnostic','child','--label',label]
        with (out/(label+'_stdout.log')).open('x') as sink:
            process=subprocess.run(command,stdout=sink,stderr=subprocess.STDOUT,text=True)
        assert process.returncode==0,(label,process.returncode)
        summary=read(out/label/'summary.json')
        assert summary['policy_models_loaded']==summary['learned_policy_actions']==summary['scored_rollouts']==summary['optimizer_updates']==0
        results.append(summary)
    original=read(OLD/'GPU_7283401/a/captured_scenes.json')
    refs={(r['case_id'],r['repeat']):r for r in original};comparisons=[]
    for label in p['processes']:
        for row in read(out/label/'captured_scenes.json'):
            ref=refs[row['case_id'],row['repeat']];differences=[];compared=[]
            for name,value in row['scene_arrays'].items():
                old=ref['scene_arrays'].get(name,{})
                if 'sha256' in value and 'sha256' in old:
                    compared.append(name)
                    if (value['dtype'],value['shape'],value['sha256'])!=(old['dtype'],old['shape'],old['sha256']):differences.append(name)
            for name in ('vis.quality.shadowsize','vis.quality.offsamples','vis.headlight.ambient','vis.headlight.diffuse','vis.headlight.specular','OpenGL'):
                if row.get(name)!=ref.get(name):differences.append(name)
            comparisons.append(dict(process=label,case=row['case_id'],repeat=row['repeat'],
                model_fields_compared=compared,different_model_or_GL_fields=differences,
                historical_extra_kinematic_reference='unavailable; new same-allocation processes have extra data captures'))
    result=dict(status='completed_two_process_zero_policy_renderer_measurement',GPU_job=job,
        utc=datetime.now(timezone.utc).isoformat(),plan=p['identity_sha256'],allocation=allocation,
        SLURM_JOB_GPUS=device,process_results=results,comparison_to_historical_passed_GPU4=comparisons,
        canonical_passing_processes=sum(r['canonical_four_reset_passed'] for r in results),
        requested_processes=2,new_policy_rollouts=0,optimizer_updates=0,policy_models_loaded=0,
        renderer_or_physics_changed=False,canonical_guard_relaxed=False,
        scope=p['scope'],caution='A completed diagnostic is not a passed renderer qualification. No root cause or policy effect follows from device-index association alone.')
    write(out/'summary.json',result);write(HERE/'LATEST.json',dict(GPU_job=job,summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print('TWO_PROCESS_RENDER_MEASUREMENT_COMPLETE',result['canonical_passing_processes'],'of2',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','parent','child'));parser.add_argument('--label',choices=('a','b'));args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='parent':parent()
    else:child(args.label)
