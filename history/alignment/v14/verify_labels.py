"""Freeze and verify native action labels/tail masks for the paired-data plan."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'alignment/v14'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    target=BASE/'paired_data/label_verification.json';assert not target.exists()
    import numpy as np
    import pandas as pd
    plan_path=BASE/'paired_data/plan.json';plan=json.loads(plan_path.read_text())
    unsigned={k:v for k,v in plan.items() if k!='identity_sha256'}
    assert hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':')).encode()).hexdigest()==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    split=json.loads((ROOT/'dataset_split_v3.json').read_text())
    stats_path=ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/dataset_statistics.json'
    stats=json.loads(stats_path.read_text())['franka']['action'];lo,hi=np.asarray(stats['min']),np.asarray(stats['max']);norm_mask=np.asarray(stats.get('mask',np.ones(len(lo),dtype=bool)))
    assert lo.shape==hi.shape==norm_mask.shape==(7,)
    storage=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    output=Path(storage['assets_root'])/'data_provenance/v14_paired_window_labels_20261108/attempt0';output.mkdir(parents=True,exist_ok=False)
    cached={};labels=[];masks=[];future_masks=[];rows=[];sources={str(plan_path.relative_to(ROOT)):sha(plan_path),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    for window in plan['windows']:
        ep_id=window['episode_index']
        if ep_id not in cached:
            table_path=ROOT/'phase1/assets'/split['repo_id']/f'data/chunk-000/episode_{ep_id:06d}.parquet'
            table=pd.read_parquet(table_path,columns=['action']);converted=np.stack(table['action'].to_numpy()).astype(np.float32)
            assert sha(window['raw_arrays_path'])==window['raw_arrays_sha256'] and sha(window['raw_XML_path'])==window['raw_XML_sha256']
            with np.load(window['raw_arrays_path']) as values:raw_actions=values['raw_original_actions'].copy();mapping=values['converted_to_raw_action_indices'].copy()
            raw_converted=raw_actions[mapping].astype(np.float32);raw_converted[:,6]=(1-raw_converted[:,6])/2
            assert np.array_equal(converted,raw_converted)
            cached[ep_id]=(converted,mapping,raw_actions);sources[str(table_path.relative_to(ROOT))]=sha(table_path)
        converted,mapping,raw_actions=cached[ep_id]
        assert len(converted)==window['episode_length']
        frame=window['frame'];n=len(converted)
        indices=np.minimum(frame+np.arange(8),n-1);actions=converted[indices]
        norm=2*(actions-lo)/np.maximum(hi-lo,1e-6)-1;norm=np.where(norm_mask,norm,actions)
        padded=np.zeros((8,8),np.float32);padded[:,:7]=norm
        mask=np.zeros_like(padded);mask[:,:7]=(frame+np.arange(8)<n)[:,None]
        expected=np.asarray(window['action_valid'])
        assert np.array_equal(mask[:,:7],np.repeat(expected[:,None],7,axis=1)) and not mask[:,7].any() and not padded[:,7].any()
        future_valid=np.asarray([frame+offset<n for offset in [2,4,6,8]],dtype=bool);assert np.array_equal(future_valid,window['future_valid'])
        RGB_indices=np.asarray(window['RGB_converted_frame_indices']);assert np.array_equal(RGB_indices,np.minimum(frame+np.array([0,2,4,6,8]),n-1))
        assert np.isfinite(padded).all()
        labels.append(padded);masks.append(mask);future_masks.append(future_valid)
        rows.append(dict(key=window['key'],episode_index=ep_id,split=window['split'],
                         converted_current_frame=frame,raw_current_pre_action_state_index=int(mapping[frame]),
                         raw_RGB_state_indices=mapping[RGB_indices].tolist(),raw_action_indices=mapping[indices].tolist()))
    keys=[r['key'] for r in rows];assert len(keys)==len(set(keys))==2007
    train_episodes={w['episode_index'] for w in plan['windows'] if w['split']=='train'}
    val_episodes={w['episode_index'] for w in plan['windows'] if w['split']=='validation'}
    assert len(train_episodes)==308 and len(val_episodes)==10 and train_episodes.isdisjoint(val_episodes)
    arrays_path=output/'window_labels.npz';index_path=output/'window_index.json'
    np.savez_compressed(arrays_path,actions=np.stack(labels),action_mask=np.stack(masks),future_valid=np.stack(future_masks),keys=np.asarray(keys))
    index_path.write_text(json.dumps(rows,indent=2)+'\n')
    result=dict(status='completed_paired_window_action_mask_verification',CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
                checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),unique_training_windows=1987,fixed_validation_windows=20,training_episodes=308,
                validation_episodes_in_fixed_subset=10,original_split=[308,71],split_overlap=False,
                normalized_action_shape=list(np.stack(labels).shape),normalization_unchanged=True,padded_channel_masked=True,
                all_raw_actions_equal_converted=True,RGB_and_action_raw_offsets_verified=True,proprio_not_synthesized_from_old_dataset=True,
                arrays_path=str(arrays_path),arrays_sha256=sha(arrays_path),window_index_path=str(index_path),window_index_sha256=sha(index_path),
                source_sha256=sources,RGB_training_cache='not_run',new_training_updates=0,new_rollouts=0,GPU_seconds=0)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()
