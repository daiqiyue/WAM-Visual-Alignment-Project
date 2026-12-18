"""Pin C0 and episode-disjoint LIBERO-10 manifests; reuse existing files."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase1/scripts'))
from prepare_assets import download_one


def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    old=json.loads((ROOT/'phase1/asset_manifest.json').read_text())
    selected=[a for a in old['assets'] if a['repo_id']=='mondo-robotics/dit4dit-model']
    for a in selected:
        p=Path(a['local_path'])
        assert a['status']=='verified' and p.stat().st_size==a['actual_bytes']
    c0={'name':'C0','initialization':'published DiT4DiT LIBERO WAM, no alignment','prior_training_scope':'libero_all','training_episodes_used_to_create_C0':0,'robot_assets':selected,'code_commits':old['code_commits'],'cosmos_revision':'0d37c7498f54cee3c599d438d895a0a4a8608064','base_action':'original DiT-B, 8 padded dimensions, horizon 8, state dim 16'}
    raw=json.dumps(c0,sort_keys=True).encode();c0['identity_sha256']=hashlib.sha256(raw).hexdigest()
    dump(ROOT/'alignment/configs/C0.json',c0)
    repo='IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot'
    data_root=ROOT/'phase1/assets'/repo
    episodes=list(map(json.loads,(data_root/'meta/episodes.jsonl').read_text().splitlines()))
    tasks=list(map(json.loads,(data_root/'meta/tasks.jsonl').read_text().splitlines()))
    entries=[];subset=[]
    for task in tasks:
        group=[e for e in episodes if task['task'] in e['tasks']]
        group.sort(key=lambda e:hashlib.sha256(f"split0:{e['episode_index']}".encode()).hexdigest())
        n_val=max(1,len(group)//5)
        for position,e in enumerate(group):
            split='validation' if position<n_val else 'train'
            entry={**e,'task_index':task['task_index'],'instruction':task['task'],'split':split}
            entries.append(entry)
        # Bound the first optimization experiment, still include all 10 tasks.
        for split,count in [('train',2),('validation',1)]:
            subset.extend([e for e in entries if e['task_index']==task['task_index'] and e['split']==split][:count])
    assert not ({e['episode_index'] for e in entries if e['split']=='train'} & {e['episode_index'] for e in entries if e['split']=='validation'})
    manifest={'repo_id':repo,'revision':'e1a223d30b896c1613f270a2bfc63d382b3de7e1','fps_nominal':20,'no_op_removed':True,'split_unit':'episode','split_rule':'per task: sort SHA256(split0:episode_id); first floor(n/5) validation','episodes':entries,'optimization_subset':subset,'scope_note':'post-training validation only: C0 may already have seen these episodes'}
    manifest['identity_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    destination=ROOT/'alignment/data_manifest.json'
    if destination.exists():
        assert json.loads(destination.read_text())['identity_sha256']==manifest['identity_sha256'],'Refusing to alter frozen data split'
    dump(destination,manifest)
    inventory=next(r for r in json.loads((ROOT/'phase1/evidence/hf_inventory.json').read_text()) if r['repo_id']==repo)
    files={f['rfilename']:f for f in inventory['files']}
    assets=[]
    for ep in subset:
        index=ep['episode_index']
        names=[f'data/chunk-000/episode_{index:06d}.parquet']+[f'videos/chunk-000/observation.images.{c}/episode_{index:06d}.mp4' for c in ['image','wrist_image']]
        for name in names:
            f=files[name]
            a={'repo_id':repo,'repo_type':'dataset','revision':inventory['revision'],'file':name,'download_bytes':f['size'],'expected_sha256':f.get('lfs',{}).get('sha256'),'local_path':str(data_root/name),'component':'libero10_alignment_subset','status':'planned'}
            assets.append(download_one(a))
            dump(ROOT/'alignment/asset_manifest.json',{'C0':c0['identity_sha256'],'data_files':assets})
    assert all(a['status']=='verified' for a in assets)
    print('Fixed',len(entries),'episodes; optimization subset',len(subset),'episodes; tasks',len(tasks),flush=True)


if __name__=='__main__':main()
