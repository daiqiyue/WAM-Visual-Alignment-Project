"""CPU-only fixed input cache; target file is separate from actor inputs."""
import datetime
import os
import numpy as np
from .common import HERE, DOMAINS, gate, read, sha, write_new, array_sha, returned_robot, executed


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=gate()
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v8.augmentation import augment_current
    import torch
    assert not torch.cuda.is_initialized()
    data=Windows('validation');cache=AugmentedCache(True)
    images=[];states=[];labels=[];masks=[];metadata=[]
    for w in plan['windows']:
        i=w['validation_index'];item=data.get(i)
        assert item['key']==w['key'] and item['episode_index']==w['episode_index']
        assert item['current_index']==w['frame'] and item['split']=='validation'
        original=item['current'];photo,pm=augment_current(original,1900000+i)
        background,bm=augment_current(item['background_current'],1900000+i)
        optical,om=cache.get(item,validation=True)
        variants=[original,photo,background,optical]
        assert all(v.instruction==original.instruction and np.array_equal(v.proprio,original.proprio) for v in variants)
        assert np.array_equal(optical.wrist_image,original.wrist_image)
        assert item['actions'].shape==item['action_mask'].shape==(8,8)
        assert not item['action_mask'][:,7].any() and np.isfinite(item['actions']).all()
        assert set(np.unique(item['actions'][:,6])) <= {0.,1.}
        rgb=np.stack([np.stack([v.image,v.wrist_image]) for v in variants]);assert rgb.shape==(4,2,256,256,3) and rgb.dtype==np.uint8
        images.append(rgb);states.append(original.proprio);labels.append(item['actions']);masks.append(item['action_mask'])
        metadata.append(dict(w,instruction=original.instruction,domains=DOMAINS,
            RGB_sha256={k:array_sha(v) for k,v in zip(DOMAINS,rgb)},proprio_sha256=array_sha(original.proprio),
            augmentations=dict(photometric=pm,background=bm,official_optical=om),
            current_only=True,teacher_actions_metric_file_only=True))
    inputs=HERE/'evidence/current_inputs.npz';targets=HERE/'evidence/metric_targets.npz'
    np.savez_compressed(inputs,RGB=np.stack(images),proprio=np.stack(states))
    np.savez_compressed(targets,actions=np.stack(labels),mask=np.stack(masks))
    meta=HERE/'evidence/input_metadata.json';write_new(meta,metadata)
    stats=read(plan['stats_path'])['franka']['action']
    fixture=np.zeros((8,8),np.float32);fixture[:,6]=np.array([-.2,.4,.49,.5,.8,1.,-1.,2.])
    returned=returned_robot(fixture,stats);actual=executed(returned)
    assert np.array_equal(actual[:,6],[1,1,1,-1,-1,-1,1,-1])
    assert not torch.cuda.is_initialized()
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),windows=20,episodes=10,
        phases=['early25','late75'],post_training_train_split_disjoint=True,all3_previous_FM_window_keys_exact=True,
        current_inputs_separate_from_future_action_metric_targets=True,no_future_RGB_saved=True,
        original_gripper_threshold_cpu_fixture_passed=True,inputs={str(p.resolve()):sha(p) for p in [inputs,targets,meta]},
        input_storage_bytes=sum(p.stat().st_size for p in [inputs,targets,meta]),GPU_compute=0,new_rollouts=0)
    write_new(HERE/'evidence/CPU_preflight.json',proof);print(proof)


if __name__=='__main__':main()
