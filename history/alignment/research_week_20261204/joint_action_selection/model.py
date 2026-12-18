"""Select intact native joint commands using a clean-fitted readout."""
import numpy as np

ARMS=('state_only','dino','dino_shuffled')
OFFSETS=(0,100003,200003,300007)

def distance(left,right):
    diff=np.abs(left-right)
    return (diff[...,:3].mean(axis=(-2,-1))+diff[...,3:6].mean(axis=(-2,-1))+diff[...,6].mean(axis=-1))/3

def inputs(state,block,center,visual=None):
    values=[state,np.eye(3)[block],center.reshape(-1)]
    if visual is not None:
        values.append(visual)
    return np.concatenate(values)

def pick(params,candidates,features):
    center=np.median(candidates,axis=0)
    guess=(np.asarray(params['out'])+((features-params['mean'])/params['scale'])@params['weight']).reshape(8,7)+center
    guess[:,6]=np.clip(guess[:,6],0,1)
    scores=distance(candidates,guess)
    return int(np.argmin(scores)),scores

def expert_controls(actions,stats):
    from v124_future_noise_medoid.consensus import normalized_actions
    assert actions.shape==(8,7) and np.all(np.isin(actions[:,6],[-1,1]))
    actor=actions.astype(float).copy()
    actor[:,6]=(1-actor[:,6])/2
    converted=normalized_actions(actor,stats)
    np.testing.assert_array_equal(np.where(converted[:,6]<.5,1,-1),actions[:,6])
    return converted
