"""CPU-only real-head contracts, metadata coverage and capacity admission."""
import copy
import io
import json
import os
from pathlib import Path
import re
import subprocess
import torch
from v33.common import ROOT,SHARED,sha,digest,write,now
from v34 import safe_storage
from v34.verify_training import same_values
from v6.checkpoint import rng,restore_rng
from v6.data import Windows
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
from v107_action_key_main.common import ASSETS as MAIN_ASSETS,plan as main_plan
from .head import ScratchMultiLayerHead

BASE = Path(__file__).parent


def fixture_tests():
    h = ScratchMultiLayerHead(32,video_dim=32).train()
    features = {layer:torch.randn(1,784,32,requires_grad=True)*100 for layer in (8,17,27)}
    actions,mask,state = torch.randn(1,8,8),torch.ones(1,8,8),torch.randn(1,1,16)
    seen=[]
    handle=h.native.dispatch.native.position_embedding.register_forward_pre_hook(lambda module,args:seen.append(args[0].tolist()))
    loss = h(features,actions,mask,state,repeats=1)
    gradients = torch.autograd.grad(loss,list(features.values()),retain_graph=True)
    handle.remove()
    assert torch.isfinite(loss) and seen == [list(range(8))]
    for grad in gradients:
        field=grad.reshape(1,2,14,2,14,32)
        assert all(float(field[:,time,:,view].float().norm())>0 for time in range(2) for view in range(2))
    assert h.memory(features).shape == (1,2352,32)
    assert all(p.dtype==torch.float32 and p.requires_grad for p in h.parameters())
    opt=torch.optim.AdamW(h.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=1e-8)
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    assert opt.state
    saved=dict(parameters=copy.deepcopy(h.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())
    buffer=io.BytesIO();torch.save(saved,buffer);buffer.seek(0);loaded=torch.load(buffer,map_location='cpu',weights_only=False)
    def step():
        opt.zero_grad(set_to_none=True)
        h({k:v.detach() for k,v in features.items()},actions,mask,state,repeats=1).backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(),1.)
        opt.step()
        return dict(parameters=copy.deepcopy(h.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())
    expected=step();h.load_state_dict(loaded['parameters']);opt.load_state_dict(loaded['optimizer']);restore_rng(loaded['rng'])
    actual=step();assert same_values(expected,actual)
    h.eval();before=rng();a=h.predict_action({k:v.detach() for k,v in features.items()},state);after=rng()
    restore_rng(before);b=h.predict_action({k:v.detach() for k,v in features.items()},state)
    assert torch.equal(a,b) and same_values(after,rng()) and a.shape==(1,8,8)
    return dict(real_vendor_head=True,CPU_reduced_width=32,no_full_C0_GPU=True,
        all3layers_both_times_both_views_action_gradients_nonzero=True,positions0to7_unchanged=True,
        full_FP32_head_and_nonzero_AdamW_RNG_next_update_replay_exact=True,
        native4step_sampler_repeat_and_RNG_exact=True,new_GPU_updates=0,new_rollouts=0)


def window_plans():
    train,val=Windows('train'),Windows('validation')
    assert len(train.episodes)==308 and len(val.episodes)==71
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    lengths={e['episode_index']:e['length'] for e in train.episodes}
    per_task={i:[] for i in range(10)};seen={i:set() for i in range(10)}
    for index in range(20000):
        spec=train.spec(index);task=spec['task_index'];key=(spec['episode_index'],spec['frame'])
        if len(per_task[task])>=500 or key in seen[task]:continue
        visit=index//10;size=len(train.groups[task]);stage=((visit%size)+(visit//size))%3
        per_task[task].append(dict(index=index,**spec,nominal_stage=stage,episode_length=lengths[spec['episode_index']]))
        seen[task].add(key)
        if all(len(rows)==500 for rows in per_task.values()):break
    assert all(len(rows)==500 for rows in per_task.values())
    manifests={}
    for count in (2500,5000):
        rows=sorted([row for task in range(10) for row in per_task[task][:count//10]],key=lambda row:row['index'])
        phases={e:set() for e in lengths}
        for row in rows:phases[row['episode_index']].add(row['nominal_stage'])
        assert len(rows)==count and len({(r['episode_index'],r['frame']) for r in rows})==count
        assert all(value=={0,1,2} for value in phases.values())
        path=BASE/f'cache_windows_{count}.json';assert not path.exists()
        write(path,dict(role='Metadata only, no frames/hidden states read',windows=count,episodes=308,
            per_task=count//10,every_episode_all3_nominal_stages=True,selection='First unique windows per task from existing clean train sampler; no performance/OOD selection',rows=rows))
        manifests[str(count)]=dict(path=str(path),sha256=sha(path),windows=count,episodes=308,per_task=count//10,every_episode_all3_stages=True)
    return manifests


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2);torch.manual_seed(111)
    assert not (BASE/'CPU_completed.json').exists()
    passed=fixture_tests()
    candidates=[];chosen=None
    # Select capacity before any model-quality observation, preserving16blocks.
    for width in (192,160,128,96,64):
        h=ScratchMultiLayerHead(width);contract=h.contract();count=contract['all_parameters']
        bound=16*count+20_000_000
        row=dict(width=width,parameters=count,max_one_full_resume_plus_terminal_inference_and_logs_bytes=bound)
        candidates.append(row)
        if bound<=160_000_000:
            chosen=dict(**row,contract=contract);del h;break
        del h
    assert chosen is not None
    manifests=window_plans();old=main_plan()
    remaining=max(0,old['all_new_reservation_bytes']-used_bytes(MAIN_ASSETS))
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(remaining+chosen['max_one_full_resume_plus_terminal_inference_and_logs_bytes'])
    qos=subprocess.check_output(['sacctmgr','-nP','show','qos','coe-ice','format=Name,MaxTRESRunMinsPU'],text=True)
    maximum=int(re.search(r'gres/gpu=(\d+)',qos).group(1))
    assert 1800+120<=maximum
    sources=old['sources'].copy()
    for relative in ['alignment/v82_action_head_contract/head.py','alignment/v83_policy_head_integration/checkpoint.py',
                     'alignment/v111_scratch_multilayer_head/head.py','alignment/v111_scratch_multilayer_head/cpu_admission.py',
                     'alignment/v111_scratch_multilayer_head/CPU.sbatch']:
        sources[relative]=sha(ROOT/relative)
    result=dict(utc=now(),status='completed_fresh_multilayer_head_CPU_architecture_metadata_capacity_only',
        CPU_job=os.environ['SLURM_JOB_ID'],CPU_tests=passed,architecture=chosen,architecture_candidates=candidates,
        cache_manifests=manifests,cache_rule='5000unique windows if actual feature bytes<=50GB; otherwise2500 before any training; RAM only, no hidden-state disk cache',
        backbone='Frozen releasedC0 only for this readout baseline; not an AGRA/alignment update',
        intended_head_updates=20000,intended_batch_windows=32,action_noise_repeats=4,learning_rate=1e-4,
        optimizer='FP32AdamW betas(.9,.95), wd1e-8, clip1',
        proposed_initial_GPU_time='2h; actual_account_limit_not_GPU_hour_budget',account_GPU_runminute_limit=maximum,
        qos_raw=qos,main_GPU_requested_minutes=1800,additional_GPU_requested_minutes=120,
        current_main_remaining_reservation_bytes=remaining,capacity=capacity,sources=sources,
        actual_new_head_GPU='not run',actual_C0_new_head_integration='not run',actual_training='not run',actual_clean='not run',
        new_GPU_updates=0,new_rollouts=0,old_models_modified=False,
        next='Implement/freeze GPU execution and full C0 smoke/restoration, then train only if actual CPU/source/resource admission remains valid; no new main/eval job from this CPU script')
    result['identity_sha256']=digest(result)
    write(BASE/'CPU_completed.json',result)
    print(json.dumps(dict(status=result['status'],architecture=chosen,candidates=candidates,capacity=capacity,
        proposed_total_concurrent_GPU_minutes=1920,actual_new_head_GPU='not run'),indent=2),flush=True)


if __name__=='__main__':main()
