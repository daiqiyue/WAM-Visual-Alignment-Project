"""Exercise the frozen materializer on one REAL committed episode, not admission.

The production constructor still requires the complete318-episode cache audit.
This explicit CPU fixture only tests current/future/camera selection, masks,
array independence and identical inputs in the two matched-background arms.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v14'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    import numpy as np
    import cv2
    from v14.data import Windows
    from v14.objective import augmented_current
    output=BASE/'training_jobs/cache_prefix_CPU.json';assert not output.exists()
    progress=json.loads((BASE/'paired_data/render_shard0.json').read_text());first=progress['completed_episodes'][0]
    metadata_path=Path(first['manifest']);assert sha(metadata_path)==first['manifest_sha256'];metadata=json.loads(metadata_path.read_text())
    assert metadata['status']=='completed_episode_image_cache' and sha(metadata['RGB_array_path'])==metadata['RGB_array_sha256']
    plan=json.loads((BASE/'paired_data/plan.json').read_text());episode=metadata['episode_index'];split=metadata['split']
    # Construct only the materialization fixture, never a production/admitted dataset.
    fixture=Windows.__new__(Windows);fixture.split=split;fixture.plan=plan
    fixture.windows={w['key']:w for w in plan['windows'] if w['episode_index']==episode}
    fixture.cache={episode:dict(RGB_path=metadata['RGB_array_path'],RGB_sha256=metadata['RGB_array_sha256'])}
    fixture.coverage=set();fixture.episodes_used=set()
    label_report=json.loads((BASE/'paired_data/label_verification.json').read_text())
    with np.load(label_report['arrays_path']) as values:
        fixture.labels={str(key):dict(actions=values['actions'][i].copy(),action_mask=values['action_mask'][i].copy(),future_valid=values['future_valid'][i].copy()) for i,key in enumerate(values['keys'])}
    checked=[]
    for key,w in fixture.windows.items():
        spec=dict(episode_index=episode,frame=w['frame'],task_index=w['task_index'],split=split)
        item=fixture.at(spec);arrays=fixture.episode(episode)
        current_index=int(np.flatnonzero(arrays['current_frames']==w['frame'])[0]);clean_index=int(np.flatnonzero(arrays['frames']==w['frame'])[0])
        assert np.array_equal(item['current'].image,arrays['clean_RGB'][clean_index,0])
        assert np.array_equal(item['current'].wrist_image,arrays['clean_RGB'][clean_index,1])
        assert np.array_equal(item['background_current'].image,arrays['background_current_RGB'][current_index,0])
        assert np.array_equal(item['background_current'].wrist_image,arrays['background_current_RGB'][current_index,1])
        for i,frame in enumerate(w['RGB_converted_frame_indices'][1:]):
            position=int(np.flatnonzero(arrays['frames']==frame)[0])
            assert np.array_equal(item['future_rgb'][i,:,:224],cv2.resize(arrays['clean_RGB'][position,0],(224,224),interpolation=cv2.INTER_AREA))
            assert np.array_equal(item['future_rgb'][i,:,224:],cv2.resize(arrays['clean_RGB'][position,1],(224,224),interpolation=cv2.INTER_AREA))
        assert item['state'].shape==(1,16) and item['actions'].shape==item['action_mask'].shape==(8,8)
        assert np.array_equal(item['action_mask'][:,:7],np.repeat(np.asarray(w['action_valid'])[:,None],7,axis=1))
        assert not item['action_mask'][:,7].any() and not item['actions'][:,7].any()
        original=[item['current'].image.copy(),item['current'].wrist_image.copy(),item['background_current'].image.copy(),item['current'].proprio.copy()]
        item['future_rgb'][:]=255-item['future_rgb']
        assert all(np.array_equal(a,b) for a,b in zip(original,[item['current'].image,item['current'].wrist_image,item['background_current'].image,item['current'].proprio]))
        np.random.seed(441);before=np.random.get_state()
        a,_=augmented_current(SimpleNamespace(mode='native_background_aug'),item,123)
        b,_=augmented_current(SimpleNamespace(mode='native_background_readout'),item,123)
        after=np.random.get_state()
        assert np.array_equal(a.image,b.image) and np.array_equal(a.wrist_image,b.wrist_image) and np.array_equal(a.proprio,b.proprio)
        assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]
        assert all(np.array_equal(a,b) for a,b in zip(original,[item['current'].image,item['current'].wrist_image,item['background_current'].image,item['current'].proprio]))
        checked.append(dict(key=key,camera_and_future_indices_exact=True,mask_exact=True,future_array_mutation_leaves_current_unchanged=True,
                            matched_background_arms_augment_input_exact=True,augmentation_does_not_consume_global_numpy_RNG=True))
    result=dict(status='completed_CPU_real_cache_prefix_materializer_test',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                episode_index=episode,split=split,windows_checked=len(checked),rows=checked,metadata=str(metadata_path),metadata_sha256=sha(metadata_path),
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),BASE/'data.py',BASE/'objective.py']},
                production_dataset_constructor_bypassed_only_for_explicit_CPU_fixture=True,full_training_admission=False,
                new_training_updates=0,new_rollouts=0,GPU_seconds=0,
                scope='Actual newly rendered data mapping on one committed episode. Not full-cache admission or a native model no-leakage/gradient test.')
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','source_sha256']},indent=2))


if __name__=='__main__':main()
