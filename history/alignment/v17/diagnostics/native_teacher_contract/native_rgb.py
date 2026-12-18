"""Loss-only native clean RGB extraction; not connected to a policy or active run."""
import hashlib
import json
import cv2
import numpy as np

def loss_only_teacher_rgb(window,data):
    assert window['data_domain']=='actual_native_pre_action_render'
    assert window['split']==data.split
    arrays=data.episode(window['episode_index'])
    assert isinstance(arrays,dict)
    indices=window['RGB_frame_indices']
    assert len(indices)==5 and indices[0]==window['current_index']
    source=[]
    for frame in indices[:2]:
        row=np.flatnonzero(arrays['frames']==frame);assert len(row)==1
        source.append(arrays['clean_RGB'][int(row[0])].copy())
    rgbs=np.stack(source)
    assert rgbs.dtype==np.uint8 and rgbs.shape==(2,2,256,256,3)
    current=window['current']
    assert np.array_equal(rgbs[0,0],current.image) and np.array_equal(rgbs[0,1],current.wrist_image)
    converted=np.concatenate([cv2.resize(rgbs[1,v],(224,224),interpolation=cv2.INTER_AREA) for v in [0,1]],axis=1)
    assert np.array_equal(converted,window['future_rgb'][0])
    return rgbs,dict(source='native audited clean_RGB',role='loss-only; not action input',RGB_indices=indices[:2],
        teacher_times=['current','first_future'],cameras=['external','wrist'],
        original_teacher_offset_semantics='Preserve old current/first-future targets; do not claim this covers all future RGB2/4/6/8 in one latent group',
        RGB_sha256=[[hashlib.sha256(rgbs[t,v].tobytes()).hexdigest() for v in [0,1]] for t in [0,1]])

def native_target_cache_key(teacher_identity,render_plan_identity,rgb_hash,time_index,view):
    assert len(rgb_hash)==64 and time_index in [0,1] and view in [0,1]
    value=dict(teacher=teacher_identity,render=render_plan_identity,RGB_sha256=rgb_hash,time_index=time_index,view=view,domain='actual_native_pre_action_render')
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
