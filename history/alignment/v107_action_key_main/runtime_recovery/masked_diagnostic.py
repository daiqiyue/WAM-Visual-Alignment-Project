"""Preserve the policy update; skip the invalid nonzero-aux diagnostic only.

Metadata inspection does not decode frames, mutate coverage, or consume RNG.
The actual loss mask and optimizer implementation are unchanged.
"""
from v66_arps.temporal import TargetTimeline
from v98_native_relation_qualification.runtime import update as original_update


def eligible_near_target(data,index):
    spec=data.spec(index)
    episode=next(e for e in data.episodes if e['episode_index']==spec['episode_index'])
    valid=TargetTimeline().targets(spec['frame'],episode['length'])['horizons'][0]['valid']
    return bool(valid),dict(episode_index=spec['episode_index'],frame=spec['frame'],episode_length=episode['length'])


def update(rt,data,index,opt,weight,diagnostic=False):
    exemption=None
    if diagnostic and rt.arm!='none':
        valid,spec=eligible_near_target(data,index)
        if not valid:
            diagnostic=False
            exemption=dict(reason='complete_near_future_target_unavailable_expected_zero_auxiliary_gradient',
                **spec,policy_loss_mask_changed=False,optimizer_update_changed=False)
    row=original_update(rt,data,index,opt,weight,diagnostic=diagnostic)
    if exemption is not None:
        assert row['auxiliary_KL']==0.,'A masked target must not silently enter auxiliary loss'
        row['diagnostic_exemption']=exemption
    return row
