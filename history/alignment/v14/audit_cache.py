"""CPU audit of all committed image-cache episodes and original data contracts."""
import datetime
import json
import os
from pathlib import Path
from .render_cache import BASE, ROOT, PLAN, sha, digest


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import numpy as np
    target=BASE/'paired_data/render_audit.json';assert not target.exists()
    plan=json.loads(PLAN.read_text());assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    rows=[];failures=[];shards=[]
    for shard in range(4):
        path=BASE/f'paired_data/render_shard{shard}.json'
        if not path.exists():failures.append(dict(shard=shard,error='missing_shard_report'));continue
        d=json.loads(path.read_text());shards.append(dict(shard=shard,status=d['status'],job_id=d['job_id']))
        if d['status']!='completed_render_shard':failures.append(dict(shard=shard,error=d['status']))
    for episode in plan['episodes']:
        path=Path(plan['asset_root'])/f'episode_{episode["episode_index"]:06d}/metadata.json'
        if not path.exists():failures.append(dict(episode_index=episode['episode_index'],error='missing_metadata'));continue
        d=json.loads(path.read_text())
        if d['status']!='completed_episode_image_cache':failures.append(dict(episode_index=episode['episode_index'],error=d['status']));continue
        assert d['plan_sha256']==plan['identity_sha256'] and d['split']==episode['split'] and d['episode_process_isolation']
        arrays_path=Path(d['RGB_array_path']);assert sha(arrays_path)==d['RGB_array_sha256']
        assert d['raw_arrays_sha256']==episode['raw_arrays_sha256'] and d['raw_XML_sha256']==episode['raw_XML_sha256']
        expected_current=sorted(int(k) for k in episode['current_windows'])
        with np.load(arrays_path) as values:
            assert np.array_equal(values['frames'],episode['frames']) and np.array_equal(values['current_frames'],expected_current)
            assert values['clean_RGB'].shape==(len(episode['frames']),2,256,256,3) and values['clean_RGB'].dtype==np.uint8
            assert values['background_current_RGB'].shape==(len(expected_current),2,256,256,3) and values['background_current_RGB'].dtype==np.uint8
            assert values['current_proprio'].shape==(len(expected_current),8) and np.isfinite(values['current_proprio']).all()
        assert len(d['quality'])==len(expected_current)
        assert all(q['physics_and_proprio_exact'] and q['restore_RGB_exact'] and q['raw_canonical_max_abs_drift']<=1e-12 for q in d['quality'])
        rows.append(dict(episode_index=episode['episode_index'],split=episode['split'],current_windows=len(expected_current),clean_states=len(episode['frames']),
                         RGB_path=str(arrays_path),RGB_sha256=d['RGB_array_sha256'],bytes=arrays_path.stat().st_size,
                         metadata_path=str(path),metadata_sha256=sha(path)))
    complete=len(rows)==318 and not failures and len(shards)==4 and all(s['status']=='completed_render_shard' for s in shards)
    result=dict(status='completed_training_image_cache_audit' if complete else 'incomplete_or_failed_training_image_cache',CPU_job=os.environ['SLURM_JOB_ID'],
                checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],shards=shards,failures=failures,
                cached_episodes=len(rows),train_episodes=sum(r['split']=='train' for r in rows),validation_episodes=sum(r['split']=='validation' for r in rows),
                unique_windows=sum(r['current_windows'] for r in rows),clean_frame_states=sum(r['clean_states'] for r in rows),RGB_cache_bytes=sum(r['bytes'] for r in rows),rows=rows,
                original_episode_split=[308,71],validation_subset_only=10,original_LeRobot_correspondence_claimed=False,
                new_training_updates=0,new_policy_rollouts=0,admitted_to_training_smoke=complete,
                next_stage='Independent C0 gradient/restore/native inference smoke for matched three arms; no full training until passed')
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    if not complete:raise SystemExit(2)


if __name__=='__main__':main()
