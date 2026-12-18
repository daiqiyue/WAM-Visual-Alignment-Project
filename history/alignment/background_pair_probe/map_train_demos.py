"""Cached action identities determine split eligibility, never RGB correspondence."""
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]


def match(target,source):
    if len(target)>len(source):return None
    anchors=sorted({int(np.argmax(np.linalg.norm(target[:,:6],axis=1))),len(target)//2})
    if any(not np.any(np.max(np.abs(source-target[i]),axis=1)<=1e-6) for i in anchors):return None
    cursor=0;indices=[]
    for row in target:
        eligible=np.flatnonzero(np.max(np.abs(source[cursor:]-row),axis=1)<=1e-6)
        if not len(eligible):return None
        cursor+=int(eligible[0]);indices.append(cursor);cursor+=1
    return np.asarray(indices,dtype=np.int64)


def main():
    output=BASE/'evidence/first_task_action_identity_mapping.json';assert not output.exists()
    source_report=ROOT/'alignment/counterfactual_data_audit/candidate_arrays_result.json'
    previous=json.loads(source_report.read_text());task=previous['selected_episode']['instruction']
    split_path=ROOT/'dataset_split_v3.json';split=json.loads(split_path.read_text())
    episodes=sorted([e for e in split['episodes'] if e['instruction']==task],key=lambda e:e['episode_index'])
    cached=Path(previous['asset_dir']).parent/'attempt1/raw_actions_all50_demos.npz'
    sources=[source_report,split_path,cached];raw={}
    with np.load(cached) as data:
        for name in data.files:
            a=data[name].astype(np.float32);a[:,6]=(1-a[:,6])/2;raw[name]=a
    rows=[];owners={name:[] for name in raw}
    for episode in episodes:
        path=ROOT/'phase1/assets'/split['repo_id']/f'data/chunk-000/episode_{episode["episode_index"]:06d}.parquet'
        sources.append(path);table=pd.read_parquet(path,columns=['action']);actions=np.stack(table['action'].to_numpy()).astype(np.float32)
        assert actions.shape==(episode['length'],7)
        candidates=[]
        for name,a in raw.items():
            indices=match(actions,a)
            if indices is not None:
                candidates.append(dict(raw_demo=name,raw_action_indices=indices.tolist(),max_abs_error=float(np.max(np.abs(actions-a[indices])))))
        row=dict(episode_index=episode['episode_index'],original_split=episode['split'],frames=len(actions),unique_match=len(candidates)==1,candidates=candidates)
        if len(candidates)==1:owners[candidates[0]['raw_demo']].append((episode['episode_index'],episode['split']))
        rows.append(row)
    eligible_train=[name for name,values in owners.items() if len(values)==1 and values[0][1]=='train']
    eligible_validation=[name for name,values in owners.items() if len(values)==1 and values[0][1]=='validation']
    assert not set(eligible_train)&set(eligible_validation)
    result=dict(status='completed_first_task_cached_action_identity_mapping',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_instruction=task,
        LIBERO_tasks_covered=1,original_converted_episodes=len(episodes),cached_raw_demos=len(raw),
        unique_converted_matches=sum(r['unique_match'] for r in rows),rows=rows,
        eligible_raw_training_demos=sorted(eligible_train),eligible_raw_validation_demos=sorted(eligible_validation),
        excluded_raw_demos_unknown_or_nonunique=[name for name,values in owners.items() if len(values)!=1],
        split_overlap=False,new_training_updates=0,new_rollouts=0,GPU_seconds=0,downloads=0,
        robot_proprio_or_RGB_join_verified=False,
        scope='Actions establish a raw-trajectory identity and retain the original episode split, not exact LeRobot states/RGB. Unknown, duplicated and ambiguous demos are excluded. Only one task is mapped.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+[Path(__file__)]})
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','original_converted_episodes','unique_converted_matches','eligible_raw_training_demos','eligible_raw_validation_demos','split_overlap','downloads']}),flush=True)


if __name__=='__main__':main()
