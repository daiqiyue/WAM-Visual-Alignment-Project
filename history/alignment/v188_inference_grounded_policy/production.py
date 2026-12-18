"""Matched native continuation with object grounding on the first inference query."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from v33.common import SHARED, allocation, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v177_cross_view_action_alignment.production import LAST, START, native
from v184_query_free_wrist_policy.production import capacity as predecessor, clean_contract
from v187_inference_query_grounding import qualify


BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v188_inference_grounded_policy'
ARM='first_inference_query_grounding'
read=qualify.read


def capacity(forecast):
    baseline=predecessor()
    proof=read(forecast)
    assert observe(proof['job'])==('COMPLETED','0:0') and proof['original_assets_preserved']
    unused=0
    for row in proof['reusable_closed_training'].values():
        receipt=read(row['receipt']);assert sha(row['receipt'])==row['receipt_sha256']
        checkpoint=Path(receipt['point']['receipt']['path'])
        assert checkpoint.is_file() and sha(checkpoint)==row['checkpoint_sha256']
        now_unused=max(0,TRAIN_BYTES-used_bytes(checkpoint.parent))
        assert now_unused<=row['unused']
        unused+=now_unused
    reserve={part:max(0,limit-used_bytes(ASSETS/part)) for part,limit in (('training',TRAIN_BYTES),('evaluation',EVAL_BYTES))}
    projected=baseline['projected_bytes']-unused+sum(reserve.values())
    return dict(utc=now(),cap=baseline['cap'],projected_bytes=projected,admitted=projected<=baseline['cap'],
                previous=baseline,closed_training_released=unused,own=reserve)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(path)==h for path,h in p['sources'].items())
    return p


def admit():
    native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/'submission.json').exists()
        job=read(qualify.BASE/'submission.json')
        validation=qualify.BASE/'verified.json';verified=read(validation)
        assert observe(job['qualification'])==observe(job['audit'])==('COMPLETED','0:0')
        receipt=qualify.BASE/f"GPU_{job['qualification']}"/'completed.json'
        assert sha(receipt)==verified['source_sha256'] and verified['gradient_windows']==6
        assert verified['first_actual_inference_step_bitwise'] and verified['only_current_wrist_direct']
        assert not verified['auxiliary_expert_actions'] and verified['policy_updates']==verified['new_rollouts']==0
        assert verified['calibration']>0 and all(min(v)>0 for v in verified['gradient_ranges'].values())
        forecast_job=read(qualify.BASE/'capacity_submission.json')['job']
        forecast=qualify.BASE/f'capacity_forecast_{forecast_job}.json'
        assert observe(forecast_job)==('COMPLETED','0:0') and read(forecast)['job']==forecast_job
        q=qualify.checked()
        labels=read(q['source'])
        history=read(native.HISTORICAL)
        cases,protocol=reference.checked()
        assert history['training_clean_only'] and history['protocol']==protocol['identity_sha256']
        sources=(Path(__file__),BASE/'development.py',BASE/'TRAIN_GPU.sbatch',BASE/'DEVELOPMENT_GPU.sbatch',
                 Path(qualify.__file__),qualify.PLAN,validation,receipt,Path(q['source']),native.HISTORICAL,
                 Path(native.__file__),reference.MANIFEST,forecast)
        p=dict(utc=now(),matched_schedule=clean_contract(history,labels),base_sha=history['initial_native_5k_sha256'],
               control=history['control'],clean_pairs=q['source'],validation=native.native_plan()['validation_indices'],
               cases=cases['case_ids'],protocol=protocol['identity_sha256'],calibration=verified['calibration'],
               capacity_forecast=str(forecast),original_clean_only=True,sources={str(f):sha(f) for f in sources})
        with storage_snapshot_lock():
            room=capacity(forecast);write(OUT/'capacity_at_admission.json',room)
            if not room['admitted']:
                write(OUT/'admission.json',dict(status='capacity_not_admitted',bytes=room['projected_bytes']));return
            p['identity_sha256']=digest(p);write(PLAN,p)
            result=submit([str(BASE/'TRAIN_GPU.sbatch')]);assert result
            write(OUT/'submission.json',dict(utc=now(),training_job=result,plan=p['identity_sha256']))


def update(policy, optimizer, ds, spec, weight, first):
    import torch

    i=spec['index']; item=ds.at(spec['window'])
    assert item['key']==spec['reference']['key'] and item['split']=='train'
    policy.train_mode();optimizer.zero_grad(set_to_none=True)
    action,_=native.actor(policy,item,i);action.backward()
    video=None
    if item['future_valid'].all():
        value=policy.video_training_pass(item['current'],item['future_rgb'],110000+i)
        value.backward();video=float(value.detach())
    label=spec['label']; aux=gradient=None
    if label:
        sample=ds.at(label['window']);assert sample['split']=='train'
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            loss,memory=qualify.objective(policy,sample['current'],label,188000+i)
            if first:
                parameters=[p for p in policy.e.transformer.parameters() if p.requires_grad]
                wrist,*lora=torch.autograd.grad(loss,[memory,*parameters],retain_graph=True,allow_unused=True)
                qualify.direct_wrist(wrist)
                magnitude=sum(float(v.float().square().sum()) for v in lora if v is not None)**.5
                assert np.isfinite(magnitude) and magnitude>0
                gradient=dict(video_lora_gradient=magnitude,direct_current_wrist=True,query_from_sampler_noise=True)
            (weight*loss).backward();aux=float(loss.detach())
    clip=torch.nn.utils.clip_grad_norm_([p for p in policy.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip)
    optimizer.step()
    return dict(step=i+1,key=item['key'],action=float(action.detach()),video=video,auxiliary=aux,gradient=gradient)


def validate(policy,p,labels):
    import torch

    ds=native.Windows('validation');actions=[];motion=[];episodes=defaultdict(list)
    reader=qualify.attention.first_reader(policy)
    policy.model.eval()
    with torch.no_grad():
        for index in p['validation']:
            item=ds.get(index)
            estimate=native.normalized_actions(policy.predict_action(item['current'],168000+index),policy.adapter.stats)
            error=np.abs(estimate[:,:6]-item['actions'][:,:6]);mask=item['action_mask'][:,:6].astype(bool)
            actions.append(dict(key=item['key'],mae=float(error[mask].mean()),first_four=float(error[:4][mask[:4]].mean())))
        for label in labels:
            window=label['window'];current=ds.at(window)['current']
            seed=186000+10000*window['episode_index']+window['frame']
            with qualify.attention.capture(reader) as tensors:
                policy.predict_action(current,seed)
            assert tensors['mask']==[True]*4
            q,k=tensors['q'][0],tensors['k'][0]
            log_probability=qualify.attention.wrist_log_distribution(q,k,reader.heads)
            target=qualify.attention.labels.label_density([label])[0,1]
            xy=(np.asarray(label['centers'])[:,1]+.5)/256.
            center=qualify.attention.labels.GRID
            mask=np.linalg.norm(xy[:,None]-center,axis=-1).min(axis=0)<=1/14
            truth=float(log_probability.exp().cpu().numpy()[mask].sum())
            nll=float(qualify.attention.loss(log_probability,target))
            episodes[window['episode_index']].append(truth)
            motion.append(dict(window=window,attention_mass=truth,attention_nll=nll))
    return dict(action=actions,motion=motion,action_mae=mean(r['mae'] for r in actions),
                first_four=mean(r['first_four'] for r in actions),
                attention_episode_macro=mean(mean(v) for v in episodes.values()),attention_nll=mean(r['attention_nll'] for r in motion))


def train():
    import gc
    import torch

    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as Archived
    from v107_action_key_main.common import plan as control_plan

    device=allocation();native.assert_training_allowed();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();job=os.environ['SLURM_JOB_ID'];out=OUT/f'GPU_{job}';out.mkdir()
    labels=read(p['clean_pairs'])['rows']['validation'];assert len(labels)==233
    control=Archived(out/'matched_runtime','none',inference=True)
    assert load(p['control']['receipt'],control,control_plan())['step']==LAST
    assert native.fingerprint(control.model)==p['control']['parameter_sha256']
    reference_file=out/'validation_matched_native_10000.json';write(reference_file,validate(control,p,labels))
    del control;gc.collect();torch.cuda.empty_cache()
    policy=native.restore(out/'runtime',native.native_plan());origin,checkpoint=native.pinned_model('none');optimizer=native.optimizer(policy)
    assert checkpoint['sha256']==p['base_sha'] and load(checkpoint,policy,origin,optimizer)['step']==START and policy.teacher is None
    ds=native.Windows('train');gradient=None;trace=out/'updates.jsonl'
    with trace.open('x',buffering=1) as stream:
        for row in p['matched_schedule']:
            entry=update(policy,optimizer,ds,row,p['calibration'],gradient is None)
            gradient=gradient or entry['gradient'];stream.write(json.dumps(entry)+'\n')
            if entry['step']%100==0:print('INFERENCE_GROUNDING_ACTUAL_UPDATES',entry['step'],flush=True)
            if entry['step'] in (7500,LAST):write(out/f"validation_{entry['step']}.json",validate(policy,p,labels))
    coverage=ds.coverage_report();assert coverage['split']=='train' and coverage['unique_episodes']==308 and gradient
    with storage_snapshot_lock():
        room=capacity(p['capacity_forecast']);write(out/'capacity_at_save.json',room);assert room['admitted']
        saved=save(ASSETS/'training'/'checkpoint_10000.pt.gz',policy,optimizer,LAST,coverage,p);assert saved['bytes']<=TRAIN_BYTES
    example=native.Windows('validation').get(0)['current'];original=state(policy,optimizer);action=policy.predict_action(example,19)
    with torch.no_grad():
        next(v for v in policy.model.parameters() if v.requires_grad).add_(.01)
        next(iter(optimizer.state.values()))['exp_avg'].add_(.02);torch.rand(3,device='cuda')
    assert load(saved,policy,p,optimizer)['step']==LAST and same_values(state(policy,optimizer),original)
    assert np.array_equal(action,policy.predict_action(example,19)) and len(policy.model.action_model.routing_trace)==32
    final=out/f'validation_{LAST}.json';a,b=read(reference_file),read(final)
    assert [r['key'] for r in a['action']]==[r['key'] for r in b['action']]
    assert [r['window'] for r in a['motion']]==[r['window'] for r in b['motion']]
    comparison=out/'comparison_clean.json';write(comparison,dict(control_sha256=sha(reference_file),candidates_sha256=sha(final),
              metrics={m:[a[m],b[m]] for m in ('action_mae','first_four','attention_episode_macro','attention_nll')}))
    point=dict(step=LAST,receipt=saved,full_restore_exact=True,fingerprint=native.fingerprint(policy.model),
               validation=str(final),validation_sha256=sha(final))
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],new_updates=LAST-START,
          coverage=coverage,gradient=gradient,updates_sha256=sha(trace),point=point,matched_validation=str(reference_file),
          comparison=str(comparison),comparison_sha256=sha(comparison),no_teacher_in_policy=True,original_clean_only=True,new_rollouts=0))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true')
    args=parser.parse_args();train() if args.train else admit()
