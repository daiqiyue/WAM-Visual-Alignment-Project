"""Select an intact action chunk from several same-observation predictions."""

import numpy as np


DRAW_OFFSETS = (0, 1_000_003, 2_000_033)


def normalized_actions(physical, stats):
    """Use the policy's training coordinates, including its gripper convention."""
    low, high = (np.asarray(stats[key],dtype=np.float64) for key in ('min','max'))
    assert low.shape==high.shape==(7,) and physical.shape[-1]==7
    mask = np.asarray(stats.get('mask',np.ones(7,dtype=bool)),dtype=bool)
    assert mask.shape==(7,)
    return np.where(mask,2*(physical-low)/np.maximum(high-low,1e-6)-1,physical)


def choose(physical, stats):
    assert physical.shape==(len(DRAW_OFFSETS),8,7) and np.isfinite(physical).all()
    values = normalized_actions(physical,stats)
    scores = np.abs(values[:,None]-values[None,:]).mean(axis=(-2,-1)).sum(axis=-1)
    # np.argmin uses the original draw whenever it ties for first.
    index=int(np.argmin(scores))
    return index,physical[index],scores


def self_test():
    stats=dict(min=[-2]*6+[0],max=[2]*6+[1],mask=[True]*7)
    base=np.zeros((3,8,7),dtype=np.float64)
    base[0,:,:6]=1.8
    base[0,:,6]=1
    base[1,:,:6]=.1
    base[2,:,:6]=-.1
    index,chunk,scores=choose(base,stats)
    assert index==1 and scores[0]>scores[1] and np.array_equal(chunk,base[1])
    assert not bool(chunk[:,6].any()) and np.shares_memory(chunk,base)
    identical=np.zeros_like(base)
    assert choose(identical,stats)[0]==0
    stats['mask'][-1]=False
    assert np.array_equal(normalized_actions(base,stats)[...,6],base[...,6])
    assert len(set(DRAW_OFFSETS))==3 and DRAW_OFFSETS[0]==0
    return dict(outlier_chunk_rejected=True,draw_unchanged=True,tie_prefers_original=True,
                native_mask_and_gripper_convention=True,fixed_unique_video_noise_offsets=True)
