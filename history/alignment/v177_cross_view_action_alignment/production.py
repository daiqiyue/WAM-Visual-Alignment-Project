"""Continue the native action model with grounded two-view object contrast."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean,median
from unittest.mock import patch

from v33.common import SHARED,allocation,digest,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe,submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import TRAIN_BYTES,EVAL_BYTES
from v168_clean_object_motion_alignment import qualify as native
from v173_full_motion_alignment.storage import capacity as previous_capacity
from v176_cross_view_object_correspondence import probe as stereo


BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v177_cross_view_action_alignment'
ARM='physical_cross_camera_alignment'
START, LAST = 5000,10000
read=native.read


def capacity():
    base=previous_capacity()
    own={k:max(0,limit-used_bytes(ASSETS/k)) for k,limit in (('training',TRAIN_BYTES),('evaluation',EVAL_BYTES))}
    n=base['projected_bytes']+sum(own.values())
    return dict(utc=now(),cap=base['cap'],projected_bytes=n,admitted=n<=base['cap'],prior=base,own=own)


def schedule(history, target):
    by_episode=defaultdict(list)
    for r in target:
        w=r['window'];assert w['split']=='train'
        by_episode[w['episode_index']].append(r)
    episodes=sorted(by_episode,key=lambda ep:digest([177,ep]))
    for rows in by_episode.values():rows.sort(key=lambda r:digest([177,r['window']]))
    planned=[]; labels=0
    for i,ref in enumerate(history['rows']):
        assert ref['index']==START+i and ref['window']['split']=='train'
        anchor=None
        if i%4==3:
            turn,which=divmod(labels,len(episodes)); rows=by_episode[episodes[which]]
            anchor=dict(rows[turn%len(rows)],object='two_objects');labels+=1
        planned.append(dict(ref,label=anchor))
    assert len(planned)==5000 and labels==1250 and len({r['window']['episode_index'] for r in planned})==308
    assert {r['label']['window']['episode_index'] for r in planned if r['label']}==set(episodes)
    return planned


def checked():
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==v for f,v in p['sources'].items())
    return p


def admit():
    native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/'submission.json').exists()
        proof=stereo.BASE/'verified.json'; qualified=read(proof)
        source=stereo.BASE/f"GPU_{qualified['job']}"/'completed.json';result=read(source);data=read(stereo.PLAN)
        assert observe(result['job'])==('COMPLETED','0:0') and sha(source)==qualified['source_sha256']
        assert result['plan']==data['identity_sha256'] and result['original_clean_only'] and result['direct_future_zero']
        assert qualified['new_rollouts']==qualified['policy_updates']==0 and result['video_lora_grad']>0
        ranking={k:v['accuracy_episode_macro'] for k,v in qualified['results']['all'].items()}
        if ranking['native_fit']<=max(ranking['native_cosine'],ranking['geometry']):
            write(OUT/'admission.json',dict(status='no_clean_cross_view_advantage',scores=ranking,source=sha(proof)));return
        history=read(native.HISTORICAL);cases,protocol=reference.checked()
        assert history['training_clean_only'] and history['protocol']==protocol['identity_sha256']
        path_sources=(Path(__file__),BASE/'development.py',BASE/'TRAIN_GPU.sbatch',native.HISTORICAL,Path(native.__file__),
                      stereo.PLAN,source,proof,reference.MANIFEST,Path(stereo.__file__))
        p=dict(utc=now(),matched_schedule=schedule(history,data['rows']['train']),base_sha=history['initial_native_5k_sha256'],
               control=history['control'],supervisor=str(source),clean_pairs=str(stereo.PLAN),validation=native.native_plan()['validation_indices'],
               cases=cases['case_ids'],protocol=protocol['identity_sha256'],original_clean_only=True,
               sources={str(f):sha(f) for f in path_sources})
        with storage_snapshot_lock():
            space=capacity();write(OUT/'capacity_at_admission.json',space)
            if not space['admitted']:
                write(OUT/'admission.json',dict(status='capacity_not_admitted',use=space['projected_bytes']));return
            p['identity_sha256']=digest(p);write(PLAN,p)
            job=submit([str(BASE/'TRAIN_GPU.sbatch')]);assert job
            write(OUT/'submission.json',dict(utc=now(),training_job=job,plan=p['identity_sha256']))


def pair_cosine(memory,label,projection,rotation):
    import torch
    pair=stereo.local_features(memory,label['centers'],projection)
    diff=torch.nn.functional.normalize(pair[1]-pair[0],dim=1)
    return (diff[0].detach()@(rotation@diff[1])).sum()


def auxiliary(memory,item,row,names,projection,head):
    from torch.nn.functional import softplus
    return softplus(-4.*pair_cosine(memory,row,projection,head))


def direct_wrist_only(grad):
    values=grad.reshape(2,14,2,14,2048)
    assert bool(values[0,:,1].any()) and not bool(values[1].any()) and not bool(values[0,:,0].any())


def calibrate(policy, train, projection, target):
    import torch
    ds=native.Windows('train');ratios=[];tasks=set();policy.train_mode()
    for row in train:
        w=row['window'];task=w['task_index']
        if task in tasks:continue
        tasks.add(task);i=len(tasks)
        item=ds.at(w);action,memory=native.actor(policy,item,177000+i)
        loss=auxiliary(memory,item,row,None,projection,target)
        a,=torch.autograd.grad(action,memory,retain_graph=True);b,=torch.autograd.grad(loss,memory)
        direct_wrist_only(b);ratio=float(a.float().norm()/b.float().norm());assert 0<ratio<1e8
        ratios.append(ratio)
    assert len(tasks)==6
    return .15*median(ratios),ratios


def validate(policy,p,labels,projection,target):
    import numpy as np
    import torch
    ds=native.Windows('validation');rows=[];matches=[];policy.model.eval()
    with torch.no_grad():
        for i in p['validation']:
            item=ds.get(i); a=native.normalized_actions(policy.predict_action(item['current'],168000+i),policy.adapter.stats)
            error=np.abs(a[:,:6]-item['actions'][:,:6]);mask=item['action_mask'][:,:6].astype(bool)
            rows.append(dict(key=item['key'],mae=float(error[mask].mean()),first_four=float(error[:4][mask[:4]].mean())))
        for label in labels:
            w=label['window']; item=ds.at(w); m=native.current(policy,item,176000+10000*w['episode_index']+w['frame'])
            cos=float(pair_cosine(m,label,projection,target));matches.append(dict(window=w,similarity=cos))
    return dict(action=rows,motion=matches,action_mae=mean(r['mae'] for r in rows),first_four=mean(r['first_four'] for r in rows),
                clean_correspondence_accuracy=mean(.5 if r['similarity']==0 else r['similarity']>0 for r in matches))


def train():
    import gc
    import numpy as np
    import torch
    from v92_checkpoint_io.checkpoint import load,save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as ControlRuntime
    from v107_action_key_main.common import plan as control_plan
    from v34.verify_training import same_values

    dev=allocation();native.assert_training_allowed();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();job=os.environ['SLURM_JOB_ID'];out=OUT/f'GPU_{job}';out.mkdir()
    target=read(p['supervisor']); landmarks=read(p['clean_pairs'])['rows']; labels=landmarks['validation']
    projection=torch.randn((2048,64),generator=torch.Generator().manual_seed(target['projection_seed'])).cuda()/64**.5
    matrix=torch.as_tensor(target['transform'],device='cuda',dtype=torch.float32)
    control=ControlRuntime(out/'matched_runtime','none',inference=True)
    assert load(p['control']['receipt'],control,control_plan())['step']==LAST and native.fingerprint(control.model)==p['control']['parameter_sha256']
    reference_path=out/'validation_matched_native_10000.json';write(reference_path,validate(control,p,labels,projection,matrix))
    del control;gc.collect();torch.cuda.empty_cache()
    policy=native.restore(out/'runtime',native.native_plan()); origin,cp=native.pinned_model('none');opt=native.optimizer(policy)
    assert cp['sha256']==p['base_sha'] and load(cp['receipt'],policy,origin,opt)['step']==START and policy.teacher is None
    weight,ratios=calibrate(policy,landmarks['train'],projection,matrix)
    write(out/'calibration.json',dict(weight=weight,memory_action_to_auxiliary=ratios,direct_future_zero=True,external_target_detached=True))
    assert load(cp['receipt'],policy,origin,opt)['step']==START
    ds=native.Windows('train'); trace=out/'updates.jsonl';grad=None
    with patch.multiple(native,auxiliary=auxiliary,assert_current=direct_wrist_only),trace.open('x',buffering=1) as stream:
        for row in p['matched_schedule']:
            entry=native.update(policy,opt,ds,row,weight,None,projection,matrix,grad is None)
            # The shared updater's generic flag refers to direct current support.
            if entry['gradient']:
                entry['gradient']['direct_wrist_only_external_detached']=True
            grad=grad or entry['gradient']; stream.write(json.dumps(entry)+'\n'); step=entry['step']
            if step%100==0:print('PHYSICAL_CROSS_VIEW_ACTUAL_UPDATE',step,flush=True)
            if step in (7500,LAST):write(out/f'validation_{step}.json',validate(policy,p,labels,projection,matrix))
    cover=ds.coverage_report(); assert cover['split']=='train' and cover['unique_episodes']==308 and grad['video_lora_gradient']>0
    with storage_snapshot_lock():
        space=capacity();write(out/'capacity_at_save.json',space);assert space['admitted']
        point=save(ASSETS/'training'/'checkpoint_10000.pt.gz',policy,opt,LAST,cover,p);assert point['bytes']<=TRAIN_BYTES
    sample=native.Windows('validation').get(0)['current'];action=policy.predict_action(sample,19); original=state(policy,opt)
    with torch.no_grad():
        next(w for w in policy.model.parameters() if w.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02);torch.rand(3,device='cuda')
    assert load(point,policy,p,opt)['step']==LAST and same_values(state(policy,opt),original)
    assert np.array_equal(action,policy.predict_action(sample,19)) and len(policy.model.action_model.routing_trace)==32
    final=out/f'validation_{LAST}.json';a,b=read(reference_path),read(final)
    assert [r['key'] for r in a['action']]==[r['key'] for r in b['action']]
    assert [r['window'] for r in a['motion']]==[r['window'] for r in b['motion']]
    comparison=out/'comparison_clean.json';write(comparison,dict(control_sha256=sha(reference_path),candidates_sha256=sha(final),
              metrics={k:[a[k],b[k]] for k in ('action_mae','first_four','clean_correspondence_accuracy')}))
    result=dict(step=LAST,receipt=point,full_restore_exact=True,fingerprint=native.fingerprint(policy.model),validation=str(final),validation_sha256=sha(final))
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],plan=p['identity_sha256'],new_updates=5000,coverage=cover,
             gradient=grad,updates_sha256=sha(trace),point=result,matched_validation=str(reference_path),comparison=str(comparison),comparison_sha256=sha(comparison),
             no_teacher_in_policy=True,original_clean_only=True,new_rollouts=0))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');train() if parser.parse_args().train else admit()
