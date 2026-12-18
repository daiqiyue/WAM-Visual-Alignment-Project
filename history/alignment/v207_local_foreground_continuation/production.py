"""Run a qualified local-foreground policy to a controlled 10k endpoint."""

from argparse import ArgumentParser
import fcntl
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from time import sleep
from unittest.mock import patch

import numpy as np

from v33.common import SHARED,allocation,digest,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe,submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import EVAL_BYTES,TRAIN_BYTES
from v166_clean_object_motion_readout.probe import read,slurm_done
from v177_cross_view_action_alignment.production import native,schedule
from v202_joint_response_training import production as previous
from v204_local_foreground_alignment import data
from v206_local_foreground_policy import trial

from . import storage


BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v207_local_foreground_continuation'
ARM='clean_local_foreground_alignment'
DEPLOYMENT_BYTES=36_000_000
LAST=10_000


def capacity(forecast,limit,evaluate=False):
    # Include v202's evaluation reserve even if it has not yet started.
    previous_room=previous.capacity(forecast,eval_needed=True)
    credits=storage.reusable(previous_room)
    train=max(0,limit-used_bytes(ASSETS/'training'))
    eval_bytes=max(0,EVAL_BYTES-used_bytes(ASSETS/'evaluation')) if evaluate else 0
    projected=previous_room['projected_bytes']-sum(x['remaining'] for x in credits.values())+train+eval_bytes
    return dict(utc=now(),cap=previous_room['cap'],projected_bytes=projected,admitted=projected<=previous_room['cap'],
                previous=previous_room,closed_training_credit=credits,own_remaining=dict(training=train,evaluation=eval_bytes),
                original_files_preserved=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def qualification(gate=None):
    short=trial.checked()
    chain=read(trial.BASE/'submission.json')
    slurm_done(chain['training'])
    slurm_done(chain['audit'])
    proof=trial.BASE/'verified.json'
    observed=read(proof)
    assert observed['job']==chain['training'] and observed['plan']==short['identity_sha256']
    assert observed['original_clean_only'] and observed['updates_per_arm']==trial.SHORT
    folder=trial.BASE/f"GPU_{observed['job']}"
    completed=folder/'completed.json'
    assert observed['source_sha256']==sha(completed)
    allowed=observed['nominate_for_direct_plus'] if gate is None else gate(observed)
    if not allowed:
        return None,dict(utc=now(),status='short_validation_gate_not_met',evidence_sha256=sha(proof))
    candidate=folder/'local_foreground_updates.jsonl'
    assert sha(candidate)==read(completed)['arms']['local_foreground']['trace_sha256']
    source=data.checked()
    history=read(native.HISTORICAL)
    cases,protocol=reference.checked()
    continuation=schedule(history,source['rows']['train'])
    assert continuation[:trial.SHORT]==short['matched_schedule'] and len(continuation)==5000
    assert history['control']['receipt']['sha256']
    assert {r['window']['split'] for r in continuation}=={'train'}
    assert len({r['window']['episode_index'] for r in continuation})==308
    assert all(not r['label'] or r['label']['window']['split']=='train' for r in continuation)
    forecast=read(previous.PLAN)['capacity_forecast']
    start=folder/'initial.json'
    assert sha(start)==read(completed)['initial_sha256']
    sources=(Path(__file__),Path(storage.__file__),BASE/'TRAIN_GPU.sbatch',BASE/'development.py',BASE/'DEVELOPMENT_GPU.sbatch',
             trial.PLAN,Path(trial.__file__),proof,completed,start,candidate,native.HISTORICAL,data.PLAN,
             Path(short['readout']),Path(forecast),previous.PLAN,reference.MANIFEST)
    return dict(utc=now(),original_clean_only=True,base_sha=short['base_sha'], control=history['control'],
                validation=short['validation'],masks_plan=short['masks_plan'],readout=short['readout'],
                matched_schedule=continuation,weight=read(start)['weight'],short_trace=str(candidate),
                cases=cases['case_ids'],protocol=protocol['identity_sha256'],capacity_forecast=forecast,
                sources={str(f):sha(f) for f in sources}),None


def admit():
    native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'admit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'submission.json').exists()
        p,reason=qualification()
        if reason:
            write(OUT/'admission.json',reason)
            return
        while True:
            with storage_snapshot_lock():
                preferred=capacity(p['capacity_forecast'],TRAIN_BYTES)
                lean={**preferred,'admitted':preferred['projected_bytes']-preferred['own_remaining']['training']
                      + max(0,DEPLOYMENT_BYTES-used_bytes(ASSETS/'training')) <= preferred['cap']}
                if preferred['admitted'] or lean['admitted']:
                    full=preferred['admitted']
                    limit=TRAIN_BYTES if full else DEPLOYMENT_BYTES
                    room=preferred if full else capacity(p['capacity_forecast'],limit)
                    if room['admitted']:
                        write(OUT/'capacity_at_admission.json',room)
                        p.update(checkpoint_limit=limit,save_optimizer=full)
                        p['identity_sha256']=digest(p)
                        assert not PLAN.exists()
                        write(PLAN,p)
                        gpu=submit(['--dependency=afterok:'+os.environ['SLURM_JOB_ID'],
                                    '--kill-on-invalid-dep=yes',str(BASE/'TRAIN_GPU.sbatch')])
                        assert gpu
                        write(OUT/'submission.json',dict(utc=now(),training_job=gpu,plan=p['identity_sha256']))
                        write(OUT/'admission.json',dict(utc=now(),status='training_submitted',job=gpu,save_optimizer=full))
                        return
                write(OUT/'capacity_wait.json',dict(utc=now(),status='active_wait_on_shared_cap',
                       cap=preferred['cap'],forecast_with_full_checkpoint=preferred['projected_bytes'],
                       full_minimum=TRAIN_BYTES, policy_only_minimum=DEPLOYMENT_BYTES,previous_files_preserved=True))
            sleep(120)


def summarize(control,candidate):
    assert [r['key'] for r in control['action']]==[r['key'] for r in candidate['action']]
    assert [r['window'] for r in control['boundaries']]==[r['window'] for r in candidate['boundaries']]
    from v206_local_foreground_policy.audit import group

    result={}
    for name,measures in (('control',control),('candidate',candidate)):
        score=np.array(list(group(measures['boundaries']).values())).mean(axis=0)
        result[name]=dict(action_mae=measures['action_mae'],first_four=measures['first_four'],
                          correct_local_pairs=float(score[0]),weighted_pair_loss=float(score[1]))
    return result


def persist(runtime,opt,coverage,p,out):
    from v92_checkpoint_io.checkpoint import save

    destination=ASSETS/'training'/'checkpoint_10000.pt.gz'
    # Encode locally first so an unexpected compression ratio cannot transiently
    # take the Shared project over its hard limit.
    with TemporaryDirectory(prefix='v207_checkpoint_',dir='/tmp') as scratch:
        staged=Path(scratch)/destination.name
        receipt=save(staged,runtime,opt,LAST,coverage,p,include_optimizer=p['save_optimizer'])
        assert receipt['bytes']+4096<=p['checkpoint_limit']
        with storage_snapshot_lock():
            room=capacity(p['capacity_forecast'],p['checkpoint_limit'])
            write(out/'capacity_at_save.json',room)
            assert room['admitted']
            destination.parent.mkdir(parents=True,exist_ok=True)
            partial=destination.with_suffix('.gz.partial')
            assert not destination.exists() and not partial.exists()
            try:
                with staged.open('rb') as source, partial.open('xb') as target:
                    shutil.copyfileobj(source,target,length=8<<20)
                assert sha(partial)==receipt['sha256']
                partial.replace(destination)
            except BaseException:
                if partial.exists():
                    partial.unlink()
                raise
    return dict(receipt,path=str(destination))


def train():
    import torch
    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as Archived
    from v107_action_key_main.common import plan as control_plan

    node=allocation()
    native.assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    job=os.environ['SLURM_JOB_ID'];out=OUT/f'GPU_{job}'
    out.mkdir()
    with np.load(p['readout'],allow_pickle=False) as archive:
        coef=torch.as_tensor(archive['coefficients'],device='cuda',dtype=torch.float32)
    head=(coef[:-data.DIM],coef[-data.DIM:])
    projection=torch.randn((2048,data.DIM),generator=torch.Generator().manual_seed(data.SEED)).cuda()/data.DIM**.5
    labels=read(p['masks_plan'])['rows']['validation']
    short=[json.loads(line) for line in Path(p['short_trace']).read_text().splitlines()]
    assert len(short)==trial.SHORT
    control=Archived(out/'control_runtime','none',inference=True)
    assert load(p['control']['receipt'],control,control_plan())['step']==LAST
    assert native.fingerprint(control.model)==p['control']['parameter_sha256'] and control.teacher is None
    control_val=out/'validation_matched_native_10000.json'
    write(control_val,trial.validate(control,p,labels,projection,head))
    del control
    gc.collect();torch.cuda.empty_cache()
    runtime=native.restore(out/'runtime',native.native_plan())
    origin,base=native.pinned_model('none')
    opt=native.optimizer(runtime)
    assert base['sha256']==p['base_sha'] and load(base['receipt'],runtime,origin,opt)['step']==5000
    ds=native.Windows('train')
    trace=out/'updates.jsonl';g=None
    with patch.multiple(native,seed=trial.seed,auxiliary=trial.loss,assert_current=trial.direct_current), trace.open('x',buffering=1) as stream:
        for i,row in enumerate(p['matched_schedule']):
            actual=native.update(runtime,opt,ds,row,p['weight'],None,projection,head,g is None)
            if i<trial.SHORT:
                assert actual==short[i],actual['step']
            g=g or actual['gradient']
            stream.write(json.dumps(actual)+'\n')
            if actual['step']%100==0:
                print('FOREGROUND_LONG_ACTUAL_STEP',actual['step'],flush=True)
            if actual['step'] in (7500,LAST):
                write(out/f"validation_{actual['step']}.json",trial.validate(runtime,p,labels,projection,head))
    cover=ds.coverage_report()
    assert cover['split']=='train' and cover['unique_episodes']==308 and runtime.teacher is None
    assert g['video_lora_gradient']>0 and g['only_current_visible_tokens_direct']
    with patch.object(native.recovery,'UPDATES',5000):
        full_memory_restore=native.recovery.roundtrip(runtime,opt,ds,p)
    assert all(full_memory_restore.values())
    receipt=persist(runtime,opt,cover,p,out)
    exemplar=native.Windows('validation').get(0)['current']
    before=native.fingerprint(runtime.model)
    command=runtime.predict_action(exemplar,19)
    original=state(runtime,opt) if p['save_optimizer'] else None
    with torch.no_grad():
        next(w for w in runtime.model.parameters() if w.requires_grad).add_(.01)
    assert load(receipt,runtime,p,opt if p['save_optimizer'] else None)['step']==LAST
    assert native.fingerprint(runtime.model)==before and np.array_equal(command,runtime.predict_action(exemplar,19))
    if p['save_optimizer']:
        assert same_values(state(runtime,opt),original)
    scored=out/'validation_10000.json';compare=out/'comparison_clean.json'
    write(compare,dict(metrics=summarize(read(control_val),read(scored)),control_sha256=sha(control_val),candidates_sha256=sha(scored)))
    point=dict(step=LAST,receipt=receipt,full_restore_exact=True,full_in_memory_restore=full_memory_restore,
               persist_optimizer=p['save_optimizer'],fingerprint=before,validation=str(scored),validation_sha256=sha(scored))
    write(out/'completed.json',dict(utc=now(),job=job,node=node['NodeList'],plan=p['identity_sha256'],new_updates=5000,
            coverage=cover,updates_sha256=sha(trace),point=point,gradient=g,no_teacher_in_policy=True,original_clean_only=True,
            matched_validation=str(control_val),comparison=str(compare),comparison_sha256=sha(compare),new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--train',action='store_true')
    train() if cli.parse_args().train else admit()
