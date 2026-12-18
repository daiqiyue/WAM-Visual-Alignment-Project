"""Localize first-action background sensitivity in the native visual memory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from expanded_plus.environment import hash_array
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v100_native_relation_evaluation.inference import restore
from v116_view_intervention.common import LOCK as INPUTS, checked as source_checked
from v116_view_intervention.probe import obs
from v142_projected_grasp.wrist_readout import coordinates


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
GEOMETRY=BASE.parent/'v142_projected_grasp/completed.json'
AXES=GEOMETRY.with_name('dataset_pixel_axes.json')
NEAREST=25
MODES=('ood','clean','external_both','wrist_both','wrist_current','wrist_future',
       'wrist_current_near','wrist_current_far','wrist_current_except_near','wrist_future_near','wrist_future_far')


def calibration():
    value=read(GEOMETRY)
    axes=read(AXES)
    assert value['used_original_clean_proprio_only'] and not value['used_Plus'] and axes['only_original_clean_images']
    assert axes['signs']==[-1,-1]
    centres=[]
    for model in value['camera_calibration'].values():
        wrist=model['geometry']['wrist']
        # The grip site in wrist-local camera coordinates is fixed by the hand mount.
        cam=np.asarray(wrist['hand_to_camera_rotation']).T @ -np.asarray(wrist['grip_to_camera_in_hand'])
        assert cam[2]<0
        xy=cam[:2]/(-cam[2]*np.tan(np.deg2rad(wrist['fovy'])/2.))*axes['signs']
        assert (np.abs(xy)<1).all()
        centres.append(xy)
    assert len(centres)==10 and np.allclose(centres,centres[0])
    return centres[0].tolist()


def masks(centre):
    d=((coordinates().reshape(-1,2)-torch.tensor(centre))*7).square().sum(-1)
    order=torch.argsort(d,stable=True)
    near=torch.zeros(196,dtype=torch.bool);far=near.clone()
    near[order[:NEAREST]]=True;far[order[-NEAREST:]]=True
    result={key:torch.zeros((2,14,2,14),dtype=torch.bool) for key in MODES}
    result['clean'][:]=True
    for label,view in (('external_both',0),('wrist_both',1)):
        result[label][:,:,view,:]=True
    for i,time in enumerate(('current','future')):
        result['wrist_'+time][i,:,1,:]=True
        result['wrist_'+time+'_near'][i,:,1,:]=near.reshape(14,14)
        result['wrist_'+time+'_far'][i,:,1,:]=far.reshape(14,14)
    result['wrist_current_except_near']=result['wrist_current']&~result['wrist_current_near']
    return {k:r.flatten() for k,r in result.items()}


def splice(clean,ood,mask):
    assert clean.keys()==ood.keys()
    assert all(f.shape == ood[layer].shape and f.shape[1]==784 for layer,f in clean.items())
    return {layer:torch.where(mask[None,:,None],clean[layer],ood[layer]) for layer in clean}


def tests():
    by_mode=masks(calibration())
    assert torch.equal(by_mode['clean'],by_mode['external_both']|by_mode['wrist_both'])
    assert torch.equal(by_mode['wrist_both'],by_mode['wrist_current']|by_mode['wrist_future'])
    assert torch.equal(by_mode['wrist_current'],by_mode['wrist_current_near']|by_mode['wrist_current_except_near'])
    for t in ('current','future'):
        n,f=(by_mode[f'wrist_{t}_{loc}'] for loc in ('near','far'))
        assert n.sum()==f.sum()==NEAREST and not bool((n&f).any())
        assert torch.isin(torch.where(n)[0],torch.where(by_mode[f'wrist_{t}'])[0]).all()
    feature=torch.arange(784,dtype=torch.float32).reshape(1,784,1)
    block=by_mode['wrist_future']
    data=splice({17:feature,20:feature+1},{17:-feature,20:-feature-1},block)
    assert torch.equal(data[20][0,block,0],feature[0,block,0]+1)
    assert torch.equal(data[17][0,~block,0],-feature[0,~block,0])
    return dict(order_2time_14row_2view_14col=True,disjoint_equal_area_patches=True,
                native_layer_coordinates_preserved=True)


def freeze():
    p=source_checked(); centre=calibration()
    pairs=[r for r in p['pairs'] if r['category']=='Background Textures']
    assert len(pairs)==40 and all(r['exact_physical_pair'] for r in pairs)
    paths=(Path(__file__),BASE/'PROBE_GPU.sbatch',INPUTS,GEOMETRY,AXES,ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh',
           ROOT/'alignment/v116_view_intervention/probe.py')
    plan=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],frozen_cases=pairs,source_plan=p['identity_sha256'],no_training=True,
              no_rollouts=True,development_only=True,centre_xy=centre,tokens_near_far=NEAREST,conditions=list(MODES),
              masks={key:torch.where(v)[0].tolist() for key,v in masks(centre).items()},tests=tests(),
              metrics='RMS of sim command translation on first four steps, plus rotation and entire eight-step block',
              sources={str(path):sha(path) for path in paths})
    plan['identity_sha256']=digest(plan)
    assert not PLAN.exists();write(PLAN,plan)
    print(centre,{k:len(v) for k,v in plan['masks'].items()},flush=True)


def tensor_digest(model):
    checksum=hashlib.sha256()
    for name,value in model.state_dict().items():
        checksum.update(name.encode())
        raw=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        checksum.update(memoryview(raw))
    return checksum.hexdigest()


@torch.no_grad()
def run():
    gpu=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    source=source_checked();plan=read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in plan['sources'].items()) and plan['source_plan']==source['identity_sha256']
    assert plan['no_training'] and plan['no_rollouts'] and plan['tests']==tests()
    keep={k:v.cuda() for k,v in masks(plan['centre_xy']).items()}
    assert all(torch.where(v.cpu())[0].tolist()==plan['masks'][k] for k,v in keep.items())
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    runtime,contract,model=restore(out/'runtime','none')
    assert model['sha256']==source['checkpoint_sha256'] and contract['teacher_objects_absent']
    before=tensor_digest(runtime.model)
    seed=source['seed'];cases=source['cases']
    captured={}
    with (out/'pairs.jsonl').open('x',buffering=1) as stream:
        for i,pair in enumerate(plan['frozen_cases']):
            clean_id=pair['clean_case_id']; shifted_id=pair['case_id']
            pristine,altered=(obs(cases[c]) for c in (clean_id,shifted_id))
            assert pristine.instruction==altered.instruction and np.array_equal(pristine.proprio,altered.proprio)
            if clean_id not in captured:
                clean_hidden,layout=runtime.action_conditioning_pass(pristine,seed)
                captured[clean_id]=(clean_hidden,layout)
            clean_hidden,layout=captured[clean_id]
            shifted_hidden, altered_layout=runtime.action_conditioning_pass(altered,seed)
            assert layout==altered_layout and layout['camera_order']==['external','wrist']
            assert layout['grid_hw']==[14,28] and layout['latent_rgb_groups']==[[0],[2,4,6,8]]
            assert not layout['GT_future_in_condition'] and set(clean_hidden)==set(runtime.required_layers)
            actions,dtypes={},{}
            for mode in MODES:
                activations=splice(clean_hidden,shifted_hidden,keep[mode])
                with patch.object(runtime,'action_conditioning_pass',return_value=(activations,layout)):
                    action=runtime.predict_action(altered,seed)
                    assert action.shape==(8,7) and np.isfinite(action).all()
                    assert runtime.model.action_model.routing_trace==list(range(8))*4
                if mode in ('ood','clean'):
                    name=shifted_id if mode=='ood' else clean_id
                    assert hash_array(action)==cases[name]['first_action_sha256'],(mode,name)
                actions[mode]=action.tolist()
                dtypes[mode]=action.dtype.str
            record=dict(case_id=shifted_id,clean_case_id=clean_id,task_index=pair['task_index'],actions=actions,dtypes=dtypes,
                        source_actions={mode:cases[name]['first_action_sha256'] for mode,name in (('ood',shifted_id),('clean',clean_id))})
            stream.write(json.dumps(record)+'\n')
            if (i+1)%10==0:print('WRIST_MEMORY_REGIONS',i+1,flush=True)
    assert tensor_digest(runtime.model)==before
    write(out/'completed.json',dict(utc=now(),plan_sha256=plan['identity_sha256'],device=gpu,
          status='completed_paired_memory_inference_only',checkpoint=model['sha256'],weights_unchanged=True,
          tested_pairs=40,exposed_development_only=True,policy_updates=0,rollouts=0,
          paired_actions_sha256=sha(out/'pairs.jsonl')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--freeze',action='store_true')
    freeze() if parser.parse_args().freeze else run()
