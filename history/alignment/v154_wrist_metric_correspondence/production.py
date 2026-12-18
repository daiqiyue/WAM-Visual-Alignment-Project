"""Scale qualified metric wrist alignment on the exact historical native schedule."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.screen import checked as baseline_plan, restore

from .prepare import BASE, PLAN as SHORT, START, read
from .prepare_native_schedule import END, NATIVE_PLAN, OUTPUT as LABELS
from .qualify import checks, update, validate
from .storage import ASSETS, TRAIN_BYTES, capacity


OUT=BASE/'production'
PLAN=OUT/'plan.json'
PREFIX=64


def qualification():
    raw, submission=read(BASE/'verified.json'),read(BASE/'submission.json')
    assert raw['job']==submission['gpu_job'] and observe(submission['verify_job'])==('COMPLETED','0:0')
    out=BASE/f"GPU_{raw['job']}"
    completed=out/'completed.json'
    assert sha(completed)==raw['source_sha256']
    real=read(completed); short=read(SHORT)
    assert real['plan']==raw['plan']==short['identity_sha256'] and real['new_plus_rollouts']==0
    assert raw['updates_per_arm']==128 and real['tests']==checks()
    if not raw['qualification_passed']:
        return None
    return dict(proof=BASE/'verified.json', completed=completed, initial=out/'initial.json',
                weight=read(out/'initial.json')['weight'], base=real['native_source'])


def freeze(q):
    native, data=read(NATIVE_PLAN),read(LABELS)
    all_verified=read(BASE/'native_schedule_submission.json')
    assert observe(all_verified['cpu_job'])==('COMPLETED','0:0') and data['job']==all_verified['cpu_job']
    for item in (native,data):
        assert item['identity_sha256']==digest({k:v for k,v in item.items() if k!='identity_sha256'})
    assert sha(NATIVE_PLAN)==data['native_schedule'] and data['plus_access'] is False
    assert q['base']==native['initial_native_5k_sha256']
    assert all(sha(k)==v for k,v in native['sources'].items())
    assert len(native['rows'])==END-START and data['summary']['eligible_steps']>=500
    manifest, protocol=reference.checked()
    assert native['protocol']==protocol['identity_sha256']
    with storage_snapshot_lock():
        cap=capacity()
        write(OUT/'capacity.json',cap)
        if not cap['admitted']:
            return False
        files=(Path(__file__), BASE/'TRAIN_GPU.sbatch', BASE/'qualify.py', BASE/'storage.py', BASE/'development.py',
               BASE/'DEVELOPMENT_GPU.sbatch', BASE/'compact_video.py', NATIVE_PLAN, LABELS, SHORT, OUT/'capacity.json',
               q['proof'],q['completed'],q['initial'], reference.MANIFEST, ROOT/'dataset_split_v3.json')
        p=dict(utc=now(),sources={str(f):sha(f) for f in files},base_5k_sha256=q['base'],weight=q['weight'],
               native_10k=native['control'],protocol=protocol['identity_sha256'],cases=manifest['case_ids'],start=START,end=END,
               clean_only=True,held_training_points=[7500,END],detached_prefix_proof_steps=PREFIX,
               deploy_step=END,real_future_in_policy_input=False)
        p['identity_sha256']=digest(p)
        write(PLAN,p)
    return True


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and p['clean_only']
    return p


def fit():
    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p, reference_rows, labels, held=checked(),read(NATIVE_PLAN)['rows'],read(LABELS)['geometry'],read(SHORT)
    schedule=[dict(index=r['index'],window=r['window'],track=labels.get(str(r['index']))) for r in reference_rows]
    job=os.environ['SLURM_JOB_ID']
    out=OUT/f'GPU_{job}'
    out.mkdir()
    rt=restore(out/'runtime',baseline_plan())
    base,cp=pinned_model('none')
    assert cp['sha256']==p['base_5k_sha256']
    opt=optimizer(rt)
    loaded=load(cp['receipt'],rt,base,opt)
    assert loaded['step']==START
    del loaded
    start_state=state(rt,opt)
    short=Windows('train')
    control_prefix=[]
    for scheduled,historical in zip(schedule[:PREFIX],reference_rows[:PREFIX],strict=True):
        result=update(rt,short,opt,scheduled,0.,False)
        matched=historical['reference']
        assert (result['key'],result['action'],result['video'])==(matched['key'],matched['action'],matched['video']),result['step']
        control_prefix.append(result)
    write(out/'matched_reference_prefix.json',dict(rows=control_prefix,exact=PREFIX,source=sha(NATIVE_PLAN)))
    load(cp['receipt'],rt,base,opt)
    assert same_values(state(rt,opt),start_state)
    del start_state
    train=Windows('train')
    traces=out/'updates.jsonl'; geometry_updates=0; influence=None
    with traces.open('x',buffering=1) as stream:
        for row in schedule:
            record=update(rt,train,opt,row,p['weight'],influence is None)
            influence=influence or record['gradient']
            geometry_updates+=record['pairs']>0
            step=record['step']; stream.write(json.dumps(record)+'\n')
            if step%100==0 or step==START+1:
                write(out/'progress.json',dict(utc=now(),step=step,geometry_updates=geometry_updates))
                print('NATIVE_METRIC_TRAIN',step,geometry_updates,flush=True)
            if step in p['held_training_points']:
                write(out/f'validation_{step}.json',validate(rt,held))
    cov=train.coverage_report()
    assert cov['unique_episodes']==308 and cov['split']=='train' and geometry_updates==len(labels)
    assert influence and influence['video_lora_norm']>0 and influence['other_direct_slots']==0
    with storage_snapshot_lock():
        space=capacity()
        write(out/'capacity_at_save.json',space)
        assert space['admitted']
        receipt=save(ASSETS/'training'/f'GPU_{job}'/'checkpoint_10000.pt.gz',rt,opt,END,cov,p,include_optimizer=True)
        assert receipt['bytes']<=TRAIN_BYTES
    current=Windows('validation').get(0)['current']
    actual=rt.predict_action(current,7); before=state(rt,opt)
    with torch.no_grad():
        next(v for v in rt.model.parameters() if v.requires_grad).add_(.02)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    loaded=load(receipt,rt,p,opt)
    assert loaded['step']==END and same_values(state(rt,opt),before) and np.array_equal(actual,rt.predict_action(current,7))
    assert len(rt.model.action_model.routing_trace)==32 and rt.teacher is None
    validation=out/f'validation_{END}.json'
    point=dict(step=END,receipt=receipt,fingerprint=fingerprint(rt.model),validation=str(validation),
               validation_sha256=sha(validation),full_restore_exact=True)
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],plan=p['identity_sha256'],
          new_updates=END-START,coverage=cov,geometric_updates=geometry_updates,moved_geometry_gradient=influence,
          new_rollouts=0,plus_training_access=False,selected=point,updates_sha256=sha(traces)))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'admit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'submission.json').exists()
        q=qualification()
        if not q:
            write(OUT/'admission_status.json',dict(status='short_run_not_qualified',utc=now()))
            return
        deadline=time.monotonic()+30*60
        while not PLAN.exists() and time.monotonic()<deadline:
            if freeze(q):
                break
            write(OUT/'admission_status.json',dict(status='waiting_for_available_shared_capacity',utc=now()))
            time.sleep(45)
        assert PLAN.exists()
        job=submit([str(BASE/'TRAIN_GPU.sbatch')])
        assert job
        write(OUT/'submission.json',dict(utc=now(),training_job=job,plan=read(PLAN)['identity_sha256']))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--admit',action='store_true')
    dispatch() if parser.parse_args().admit else fit()
