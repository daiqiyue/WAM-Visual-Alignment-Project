"""Continue the independently qualified joint response objective into a fixed 10k policy."""

from argparse import ArgumentParser
import fcntl
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import SHARED, allocation, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v173_full_motion_alignment.production import compare_clean
from v191_motion_choice_policy import production as prior
from v195_clean_action_response import screen as physical
from v200_joint_response_alignment import qualification as qualified

from . import storage


BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v202_joint_response_training'
ARM='joint_action_response_alignment'
LAST=10_000


def capacity(forecast,*,eval_needed=False):
    old=storage.previous_capacity(forecast,evaluation=True)
    closed=storage.wrist_evaluation_credit(old)
    active=dict(training=max(0,TRAIN_BYTES-used_bytes(ASSETS/'training')),
                evaluation=max(0,EVAL_BYTES-used_bytes(ASSETS/'evaluation')) if eval_needed else 0)
    limit=old['cap']; predicted=old['projected_bytes']-closed['bytes']+sum(active.values())
    return dict(utc=now(),cap=limit,projected_bytes=predicted,admitted=predicted<=limit,
                previous=old,own=active,closed_wrist_evaluation=closed,original_assets_preserved=True)


def checked():
    p=physical.read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def admit():
    from v107_action_key_main.common import assert_training_allowed

    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'admit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/'submission.json').exists()
        q=qualified.checked(); source=qualified.BASE/'verified.json'
        summary=physical.read(source); receipts=physical.read(qualified.BASE/'submission.json')
        assert observe(receipts['gpu'])==observe(receipts['verify'])==('COMPLETED','0:0')
        assert summary['job']==receipts['gpu'] and summary['plan']==q['identity_sha256'] and summary['restore_exact']
        gpu=qualified.BASE/f"GPU_{summary['job']}"
        full=gpu/'completed.json'; assert sha(full)==summary['source']
        if not summary['short_clean_gate']:
            write(OUT/'admission.json',dict(utc=now(),status='short_clean_gate_not_met',source_sha256=sha(source)))
            return
        result=physical.read(full); initial=gpu/'initial.json'
        trace=gpu/'joint_response_updates.jsonl'
        assert sha(trace)==result['arms']['joint_response']['trace_sha256']
        history=physical.read(qualified.HISTORICAL); manifest,protocol=reference.checked()
        fixed=history['matched_schedule']
        assert fixed[:qualified.STEPS]==q['schedule'] and len(fixed)==5000
        assert history['base_5k_sha256']==q['base_5k_sha256']
        assert len({r['window']['episode_index'] for r in fixed})==308
        assert all(r['window']['split']=='train' and (not r['label'] or r['label']['window']['split']=='train') for r in fixed)
        assert history['cases']==manifest['case_ids'] and history['protocol']==protocol['identity_sha256']
        forecast=Path(prior.checked()['capacity_forecast'])
        paths=(Path(__file__),Path(storage.__file__),BASE/'TRAIN_GPU.sbatch',BASE/'development.py',BASE/'DEVELOPMENT_GPU.sbatch',
               qualified.PLAN,qualified.READOUT,Path(qualified.__file__),qualified.HISTORICAL,physical.SOURCE,
               source,full,initial,trace,forecast,prior.PLAN,reference.MANIFEST)
        p=dict(utc=now(),original_clean_only=True,base_5k_sha256=q['base_5k_sha256'], control=history['control'],
               validation=q['validation'], cases=manifest['case_ids'],protocol=protocol['identity_sha256'],
               readout=str(qualified.READOUT),weight=physical.read(initial)['weight'],short_trace=str(trace),
               matched_schedule=fixed,capacity_forecast=str(forecast), sources={str(f):sha(f) for f in paths})
        with storage_snapshot_lock():
            room=capacity(forecast)
            write(OUT/'capacity_at_admission.json',room)
            if not room['admitted']:
                write(OUT/'admission.json',dict(utc=now(),status='training_capacity_not_admitted',forecast=room['projected_bytes']))
                return
            p['identity_sha256']=digest(p);write(PLAN,p)
            job=submit(['--dependency=afterok:'+os.environ['SLURM_JOB_ID'],str(BASE/'TRAIN_GPU.sbatch')]); assert job
            write(OUT/'submission.json',dict(utc=now(),training_job=job,plan=p['identity_sha256']))
            print(job,flush=True)


def train():
    import torch
    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as Archived
    from v107_action_key_main.common import plan as control_plan
    from v168_clean_object_motion_alignment import qualify as native

    device=allocation();native.assert_training_allowed();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); job=os.environ['SLURM_JOB_ID']; out=OUT/f'GPU_{job}';out.mkdir()
    readout=physical.read(p['readout']);assert readout['trained_only_original_clean']
    head=(torch.as_tensor(readout['weights'],device='cuda',dtype=torch.float32),
          {split:{k:torch.as_tensor(v,device='cuda',dtype=torch.float32) for k,v in offsets.items()}
           for split,offsets in readout['bias'].items()})
    projection=(torch.randn(2048,16,generator=torch.Generator().manual_seed(19600))/2048**.5).cuda()
    labels=physical.read(physical.SOURCE)['rows']['validation'];trace=out/'updates.jsonl';gradient=None
    short=[json.loads(line) for line in Path(p['short_trace']).read_text().splitlines()]
    assert len(short)==qualified.STEPS
    with patch.multiple(native,prediction=qualified.prediction,seed=qualified.seed):
        control=Archived(out/'matched_runtime','none',inference=True)
        assert load(p['control']['receipt'],control,control_plan())['step']==LAST
        assert native.fingerprint(control.model)==p['control']['parameter_sha256'] and control.teacher is None
        reference_path=out/'validation_matched_native_10000.json'
        write(reference_path,native.validate(control,p,labels,None,projection,head))
        del control
        gc.collect();torch.cuda.empty_cache()
        rt=native.restore(out/'runtime',native.native_plan());original,checkpoint=native.pinned_model('none');opt=native.optimizer(rt)
        assert checkpoint['sha256']==p['base_5k_sha256'] and load(checkpoint['receipt'],rt,original,opt)['step']==5000
        dataset=native.Windows('train')
        with trace.open('x',buffering=1) as stream:
            for i,row in enumerate(p['matched_schedule']):
                actual=native.update(rt,opt,dataset,row,p['weight'],None,projection,head,gradient is None)
                gradient=gradient or actual['gradient']
                if i<qualified.STEPS:
                    assert actual==short[i],actual['step']
                stream.write(json.dumps(actual)+'\n')
                if actual['step']%100==0:print('JOINT_RESPONSE_ACTUAL_UPDATE',actual['step'],flush=True)
                if actual['step'] in (7500,LAST):
                    write(out/f"validation_{actual['step']}.json",native.validate(rt,p,labels,None,projection,head))
    cover=dataset.coverage_report();assert cover['split']=='train' and cover['unique_episodes']==308
    assert gradient['video_lora_gradient']>0 and gradient['only_current_visible_tokens_direct'] and rt.teacher is None
    with storage_snapshot_lock():
        fit=capacity(p['capacity_forecast']);write(out/'capacity_at_save.json',fit);assert fit['admitted']
        receipt=save(ASSETS/'training'/'checkpoint_10000.pt.gz',rt,opt,LAST,cover,p)
        assert receipt['bytes']<=TRAIN_BYTES
    example=native.Windows('validation').get(0)['current']; predicted=rt.predict_action(example,19); restored=state(rt,opt)
    with torch.no_grad():
        next(w for w in rt.model.parameters() if w.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3,device='cuda')
    assert load(receipt,rt,p,opt)['step']==LAST and same_values(state(rt,opt),restored)
    assert np.array_equal(predicted,rt.predict_action(example,19))
    v=out/'validation_10000.json'; cp=out/'comparison_clean.json'
    write(cp,dict(**compare_clean(physical.read(reference_path),physical.read(v)),control_sha256=sha(reference_path),candidates_sha256=sha(v)))
    point=dict(step=LAST,receipt=receipt,full_restore_exact=True,fingerprint=native.fingerprint(rt.model),validation=str(v),validation_sha256=sha(v))
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],new_updates=5000,
            coverage=cover,updates_sha256=sha(trace),point=point,gradient=gradient,no_teacher_in_policy=True,original_clean_only=True,
            matched_validation=str(reference_path),comparison=str(cp),comparison_sha256=sha(cp),new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--train',action='store_true')
    train() if cli.parse_args().train else admit()
