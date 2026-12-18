"""Freeze expanded split and new evaluation lists without observing new outcomes."""
from .common import *
from collections import Counter

def main():
 old=json.loads((ROOT/'alignment/data_manifest.json').read_text())
 episodes=old['episodes'];assert len(episodes)==379
 # Preserve the entire old episode-level split, including all 71 held-out episodes.
 split=freeze(ROOT/'dataset_split_v3.json',{'repo_id':old['repo_id'],'revision':old['revision'],'parent_split':old['identity_sha256'],'episodes':episodes,'split_rule':'unchanged v2 episode-level split; use ALL eligible train episodes','fps_nominal':20,'no_op_removed':True,'scope':'post-training holdout, C0 may have seen all episodes','eligibility':'all metadata episodes with length>=9; tails padded with masks'})
 print('SPLIT',Counter(x['split'] for x in episodes),flush=True)
 from types import SimpleNamespace
 train=SimpleNamespace(episodes=sorted([e for e in episodes if e['split']=='train'],key=lambda e:(e['task_index'],e['episode_index'])))
 validation=SimpleNamespace(episodes=sorted([e for e in episodes if e['split']=='validation'],key=lambda e:(e['task_index'],e['episode_index'])))
 # No teacher/policy outputs enter selection. Stages use trajectory progress thirds.
 diagnostic=[]
 for task in range(10):
  eps=[e for e in train.episodes if e['task_index']==task]
  ep=sorted(eps,key=lambda e:digest(['svam-diagnostic-v3',e['episode_index']]))[0]
  for stage,fraction in [('early',.15),('middle',.5),('late',.85)]:
   diagnostic.append({'episode_index':ep['episode_index'],'frame':int((ep['length']-9)*fraction),'task_index':task,'stage':stage,'seed':30000+len(diagnostic),'split':'train'})
 generated=list(diagnostic)
 # 300 train cases, dispersed across 308 train episodes, not generated-quality selected.
 for task in range(10):
  eps=sorted([e for e in train.episodes if e['task_index']==task],key=lambda e:digest(['svam-corpus-v3',e['episode_index']]))
  for i in range(27):
   ep=eps[i%len(eps)];frame=int((ep['length']-9)*[.2,.5,.8][i%3])
   generated.append({'episode_index':ep['episode_index'],'frame':frame,'task_index':task,'stage':['early','middle','late'][i%3],'seed':30000+len(generated),'split':'train'})
 val=[]
 for task in range(10):
  ep=next(e for e in validation.episodes if e['task_index']==task)
  for fraction in [.2,.5,.8]:val.append({'episode_index':ep['episode_index'],'frame':int((ep['length']-9)*fraction),'task_index':task,'seed':40000+len(val),'split':'validation'})
 freeze(BASE/'svam_corpus_plan.json',{'split_identity':split['identity_sha256'],'diagnostic_first':30,'train':generated,'validation':val,'selection':'fixed trajectory progress, no generated-quality filtering','condition_steps':20,'native_horizon_RGB_offsets':[0,2,4,6,8]})
 # Reuse official metadata, exclude ALL previously exposed dev/formal variants.
 oldeval=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
 variants_path=ROOT/'alignment/evidence/plus_variant_metadata.json'
 if not variants_path.exists():
  choices=list((ROOT/'alignment/evidence').glob('*variant*'))
  print('variant metadata candidates',choices)
 else:print(variants_path)
 write(BASE/'evidence/data_metadata_audit.json',{'episodes_by_task_split':{str(t):dict(Counter(e['split'] for e in episodes if e['task_index']==t)) for t in range(10)},'frames_by_split':{s:sum(e['length'] for e in episodes if e['split']==s) for s in ['train','validation']},'old_validation_preserved':True,'no_60_window_limit':True})
 inv=next(x for x in json.loads((ROOT/'phase1/evidence/hf_inventory.json').read_text()) if x['repo_id']==old['repo_id'])
 files={f['rfilename']:f for f in inv['files']};assets=[]
 for ep in episodes:
  idx=ep['episode_index']
  for name in [f'data/chunk-000/episode_{idx:06d}.parquet']+[f'videos/chunk-000/observation.images.{c}/episode_{idx:06d}.mp4' for c in ['image','wrist_image']]:
   f=files[name];assets.append({'repo_id':old['repo_id'],'repo_type':'dataset','revision':old['revision'],'file':name,'download_bytes':f['size'],'expected_sha256':f.get('lfs',{}).get('sha256'),'local_path':str(ROOT/'phase1/assets'/old['repo_id']/name),'component':'libero10_expanded_v3','status':'planned'})
 write(BASE/'data_assets_plan.json',{'files':assets,'total_bytes':sum(x['download_bytes'] for x in assets),'old_disk_gate_disabled_by_user':True})
if __name__=='__main__':main()
