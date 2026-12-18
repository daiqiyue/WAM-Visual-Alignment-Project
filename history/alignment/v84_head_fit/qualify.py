"""16 actual updates, saved optimizer moments, new Runtime exact replay."""
import gc
import json
import os
import time
import traceback
import torch
from v33.common import allocation,write,now,sha
from v6.data import Windows
from v6.checkpoint import rng
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint,snapshot
from v34.verify_training import same_values
from .core import BASE,ASSETS,build,plan,non_head_fingerprint
from .checkpoint import save,load,cpu_copy
from .update import update,evaluate,coverage


def checkpoint_state(rt,opt):
    return dict(parameters={n:q.detach().cpu().clone() for n,q in rt.model.named_parameters() if q.requires_grad},
                optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=plan();assert p['qualification']['retained_updates']==16
    assert json.loads((BASE/'CPU_preflight.json').read_text())['plan_sha256']==p['identity_sha256']
    from v34 import safe_storage
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(p['shared_capacity_reservation_bytes'])
    out=ASSETS/'qualification'/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    local=BASE/('qualification_'+os.environ['SLURM_JOB_ID']);local.mkdir();snapshot(local,p)
    interface,scope='learned32','reference_full';rt,opt=build(local,interface,scope,p)
    train,val=Windows('train'),Windows('validation')
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    assert len(train.episodes)==308 and len(val.episodes)==71
    for i,expected in p['train_samples'].items():assert train.get(int(i))['key']==expected['key']
    for i,expected in p['validation_samples'].items():assert val.get(int(i))['key']==expected['key']
    initial=fingerprint(rt.model);initial_head=fingerprint(rt.model.action_model.native)
    video0=fingerprint(rt.e.transformer);nonhead0=non_head_fingerprint(rt)
    before=dict(train=evaluate(rt,train,p['train_indices'],interface),validation=evaluate(rt,val,p['validation_indices'],interface))
    write(out/'offline_00000.json',before)
    rows=[];started=time.perf_counter()
    for step in range(16):
        item=train.get(p['train_indices'][step%len(p['train_indices'])]);row=update(rt,item,step,opt,interface);rows.append(row)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(local/'status.json',dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],retained_updates=step+1))
    update_seconds=time.perf_counter()-started
    assert initial!=fingerprint(rt.model) and initial_head!=fingerprint(rt.model.action_model.native)
    assert video0!=fingerprint(rt.e.transformer)
    after=dict(train=evaluate(rt,train,p['train_indices'],interface),validation=evaluate(rt,val,p['validation_indices'],interface))
    write(out/'offline_00016.json',after)
    record=save(out/'checkpoint_00016.pt',rt,opt,16,coverage(rows),p,include_optimizer=True)
    item=train.get(p['train_indices'][16%len(p['train_indices'])])
    expected_row=update(rt,item,16,opt,interface);expected=checkpoint_state(rt,opt)
    del rt,opt;gc.collect();torch.cuda.empty_cache()
    # A genuinely reconstructed whole Runtime: no reused module/optimizer/cache.
    restored,opt=build(local/'fresh_restore',interface,scope,p)
    state=load(record['path'],restored,p,opt);assert state['step']==16;del state
    actual_row=update(restored,item,16,opt,interface);actual=checkpoint_state(restored,opt)
    assert same_values(expected,actual),'Fresh-runtime full parameters/optimizer/RNG next-update mismatch'
    for key in ['step','sample','action_loss','video_loss','grad_norm']:assert expected_row[key]==actual_row[key],key
    compared_parameters=len(expected['parameters']);compared_states=len(expected['optimizer']['state'])
    del expected,actual
    state=load(record['path'],restored,p,opt);assert state['step']==16;del state
    assert json.loads((local/'initialization.json').read_text())==restored.initialization
    current=val.get(p['validation_indices'][0])['current'];a=restored.predict_action(current,900+p['validation_indices'][0])
    assert a.shape==(8,7) and __import__('numpy').isfinite(a).all()
    result=dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],GPU_name=torch.cuda.get_device_name(),
                plan_sha256=p['identity_sha256'],interface=interface,scope=scope,retained_updates=16,
                additional_replay_updates_executed=2,total_actual_optimizer_step_calls=18,
                checkpoint=record,initial_trainables_sha256=initial,initial_native_head_sha256=initial_head,
                initial_video_LoRA_sha256=video0,initial_non_head_trainables_sha256=nonhead0,
                final_trainables_sha256=fingerprint(restored.model),native_head_parameters_changed=True,
                video_LoRA_parameters_changed=True,optimizer_group_settings=restored.initialization['optimizer_groups'],
                fresh_Runtime_constructed=True,full_parameter_optimizer_RNG_next_update_exact=True,
                exact_loss_keys=['action_loss','video_loss','grad_norm'],compared_parameter_tensors=compared_parameters,
                compared_optimizer_parameter_states=compared_states,retained_coverage=coverage(rows),
                validation_before=before,validation_after=after,first_policy_physical_actions=a.tolist(),
                retained_update_wall_seconds=update_seconds,capacity=capacity,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                new_rollouts=0,old_trained_checkpoint_loaded=False,main_or_pilot_automatically_launched=False)
    write(out/'completed.json',result)
    write(BASE/'qualification_GPU_completed.json',dict(status='completed',results=str(out),source_sha256=sha(out/'completed.json'),plan_sha256=p['identity_sha256']))
    print('Completed16 and fresh-Runtime nonzero optimizer exact replay',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'qualification_failed.json',dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
