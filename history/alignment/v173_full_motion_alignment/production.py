"""Train a full matched native-memory policy using the frozen clean motion supervisor."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
from pathlib import Path

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read
from v168_clean_object_motion_alignment import qualify as native
from v172_motion_gated_alignment import preflight

from .storage import ASSETS, TRAIN_BYTES, EVAL_BYTES, capacity


BASE = Path(__file__).resolve().parent
OUT = BASE/'production'
PLAN = OUT/'plan.json'
START, LAST = 5000, 10000
ARM = 'full_object_motion_gated_alignment'


def schedule(history, rows):
    by_episode = defaultdict(lambda: defaultdict(list))
    for row in rows:
        window = row['window']; assert window['split']=='train'
        by_episode[window['episode_index']][bool(row['moves'])].append(row)
    episodes = sorted(by_episode,key=lambda ep:digest([173,ep]))
    for phase_groups in by_episode.values():
        for group in phase_groups.values():
            group.sort(key=lambda row:digest([173,row['object'],row['window']]))
    schedule = []; label_index = 0
    for i,entry in enumerate(history['rows']):
        row = dict(entry,label=None)
        assert row['index']==START+i and row['window']['split']=='train'
        if i%4==3:
            cycle, demo_index = divmod(label_index,len(episodes))
            choices = by_episode[episodes[demo_index]]
            phase = bool((cycle+demo_index)%2)
            if phase not in choices:
                phase = not phase
            group = choices[phase]
            pick = cycle//2 if len(choices)==2 else cycle
            row['label']=group[pick%len(group)]; label_index+=1
        schedule.append(row)
    extra=[r['label'] for r in schedule if r['label']]
    seen={r['window']['episode_index'] for r in extra}
    assert len(schedule)==LAST-START and len(extra)==1250 and seen==set(episodes) and len(seen)==279
    assert len({r['window']['episode_index'] for r in schedule})==308 and {x['moves'] for x in extra}=={False,True}
    return schedule


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items()) and p['original_clean_only']
    return p


def admit():
    import os
    from v107_action_key_main.common import assert_training_allowed
    from v110_key_selected_evaluation.dispatch_ood import submit
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v121_adapter_interpolation import evaluation as reference
    from v166_clean_object_motion_readout.probe import slurm_done

    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/'submission.json').exists()
        previous=preflight.BASE/'verified.json'; verdict=read(previous); slurm_done(verdict['job'])
        receipt=preflight.BASE/f"GPU_{verdict['job']}"/'completed.json'; actual=read(receipt)
        assert sha(receipt)==verdict['source_sha256'] and actual['weights_unchanged'] and actual['training_updates']==0
        assert verdict['n']==20 and verdict['max_prediction_delta']<=2e-6 and min(verdict['auxiliary_video_gradient_range'])>0
        supervisor=Path(actual['frozen_readout']); assert sha(supervisor)==verdict['frozen_readout_sha256']
        v172=read(preflight.PLAN); assert actual['plan']==v172['identity_sha256']
        source=read(preflight.SOURCE); assert source['original_clean_only'] and read(supervisor)['only_clean_train_fit']
        history=read(native.HISTORICAL); assert history['training_clean_only']
        matched=schedule(history,source['rows']['train']); manifest,protocol=reference.checked()
        assert history['protocol']==protocol['identity_sha256']
        from v107_action_key_main.common import BASE as CONTROL
        inputs=(CONTROL/'plan.json',Path(__file__),BASE/'storage.py',BASE/'TRAIN_GPU.sbatch',previous,receipt,preflight.PLAN,
                preflight.SOURCE,supervisor,native.HISTORICAL,reference.MANIFEST,Path(native.__file__),Path(preflight.__file__))
        p=dict(utc=now(),base_5k_sha256=history['initial_native_5k_sha256'],control=history['control'],
               validation=native.native_plan()['validation_indices'],motion_source=str(preflight.SOURCE),matched_schedule=matched,
               motion_scale=verdict['calibration'],supervisor=str(supervisor),supervisor_sha256=sha(supervisor),
               cases=manifest['case_ids'],protocol=protocol['identity_sha256'],original_clean_only=True,
               sources={str(f):sha(f) for f in inputs})
        with storage_snapshot_lock():
            space=capacity();write(OUT/'capacity_at_admission.json',space)
            if not space['admitted']:
                write(OUT/'admission.json',dict(status='capacity_not_admitted',capacity=sha(OUT/'capacity_at_admission.json')))
                return
            p['identity_sha256']=digest(p);write(PLAN,p)
            job=submit([str(BASE/'TRAIN_GPU.sbatch')]); assert job
            write(OUT/'submission.json',dict(utc=now(),training_job=job,plan=p['identity_sha256']))
            print(job,flush=True)


def apply_readout(memory,item,row,names,projection,head):
    x=preflight.features(item['current'].proprio,row,names,memory,projection)
    predicted,_=preflight.predict(x,head)
    return predicted


def compare_clean(reference, candidate):
    from statistics import mean
    from v168_clean_object_motion_alignment.audit import split_errors
    from v166_clean_object_motion_readout.audit import interval

    assert [r['key'] for r in reference['action']]==[r['key'] for r in candidate['action']]
    assert len(candidate['action'])==142
    assert [(r['window'],r['object'],r['moves']) for r in reference['motion']]==[(r['window'],r['object'],r['moves']) for r in candidate['motion']]
    left,right=map(split_errors,(reference,candidate)); phases={}
    for phase in (False,True):
        assert left[phase].keys()==right[phase].keys()
        deltas=[right[phase][ep]-score for ep,score in left[phase].items()]
        phases['moving' if phase else 'still']=dict(episodes=len(deltas),matched=mean(left[phase].values()),
            aligned=mean(right[phase].values()),difference=mean(deltas),episode95_m=interval(deltas))
    action={k:{'matched':reference[k],'aligned':candidate[k]} for k in ('action_mae','first_four')}
    return dict(motion=phases, action=action)


def train():
    import gc
    import random
    import os
    from unittest.mock import patch
    import numpy as np
    import torch

    from v33.common import allocation
    from v92_checkpoint_io.checkpoint import load,save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as ControlRuntime
    from v107_action_key_main.common import plan as control_plan
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v34.verify_training import same_values

    node=allocation(); native.assert_training_allowed(); assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();job=os.environ['SLURM_JOB_ID']; out=OUT/f'GPU_{job}';out.mkdir()
    proof=read(p['supervisor']); assert sha(p['supervisor'])==p['supervisor_sha256']
    names=proof['names']; head=tuple(torch.tensor(w,device='cuda',dtype=torch.float32) for w in proof['weights'])
    assert all(not w.requires_grad and torch.isfinite(w).all() for w in head)
    labels=[r for r in read(p['motion_source'])['rows']['validation'] if r['object'] in names]
    assert len(labels)==876
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    ds=native.Windows('train'); stream=out/'updates.jsonl'; grad=None
    with patch.object(native,'prediction',apply_readout):
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        control=ControlRuntime(out/'matched_runtime','none',inference=True)
        assert load(p['control']['receipt'],control,control_plan())['step']==LAST
        assert native.fingerprint(control.model)==p['control']['parameter_sha256'] and control.teacher is None
        control_path=out/'validation_matched_native_10000.json'
        write(control_path,native.validate(control,p,labels,names,projection,head))
        del control
        gc.collect();torch.cuda.empty_cache()
        policy=native.restore(out/'runtime',native.native_plan()); base,cp=native.pinned_model('none'); opt=native.optimizer(policy)
        assert cp['sha256']==p['base_5k_sha256'] and load(cp['receipt'],policy,base,opt)['step']==START and policy.teacher is None
        with stream.open('x',buffering=1) as f:
            for row in p['matched_schedule']:
                result=native.update(policy,opt,ds,row,p['motion_scale'],names,projection,head,grad is None)
                grad=grad or result['gradient']
                f.write(json.dumps(result)+'\n')
                step=result['step']
                if step%100==0:print('FULL_CLEAN_MOTION_ACTUAL_UPDATE',step,flush=True)
                if step in (7500,LAST):
                    path=out/f'validation_{step}.json'
                    write(path,native.validate(policy,p,labels,names,projection,head))
    cover=ds.coverage_report(); assert cover['split']=='train' and cover['unique_episodes']==308 and grad['video_lora_gradient']>0
    with storage_snapshot_lock():
        space=capacity();write(out/'capacity_at_save.json',space);assert space['admitted']
        point=save(ASSETS/'training'/'checkpoint_10000.pt.gz',policy,opt,LAST,cover,p)
        assert point['bytes']<=TRAIN_BYTES
    item=native.Windows('validation').get(0); action=policy.predict_action(item['current'],19); original=state(policy,opt)
    with torch.no_grad():
        next(w for w in policy.model.parameters() if w.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3,device='cuda')
    assert load(point,policy,p,opt)['step']==LAST and same_values(state(policy,opt),original)
    assert np.array_equal(action,policy.predict_action(item['current'],19)) and len(policy.model.action_model.routing_trace)==32
    validation=out/f'validation_{LAST}.json'
    comparison=out/'comparison_clean.json'
    write(comparison,dict(**compare_clean(read(control_path),read(validation)),control_sha256=sha(control_path),candidates_sha256=sha(validation)))
    result=dict(step=LAST,receipt=point,full_restore_exact=True,fingerprint=native.fingerprint(policy.model),
                validation=str(validation),validation_sha256=sha(validation))
    write(out/'completed.json',dict(utc=now(),job=job,node=node['NodeList'],plan=p['identity_sha256'],new_updates=LAST-START,
      coverage=cover,updates_sha256=sha(stream),point=result,gradient=grad,no_teacher_in_policy=True,original_clean_only=True,
      matched_validation=str(control_path),comparison=str(comparison),comparison_sha256=sha(comparison),new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--train',action='store_true')
    train() if cli.parse_args().train else admit()
