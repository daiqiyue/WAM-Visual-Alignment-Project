"""Inventory actual teacher/cache files without loading GPU models or credentials."""
from .common import *
import argparse

def sha(path):
 value=hashlib.sha256()
 with path.open('rb') as stream:
  while block:=stream.read(8*1024*1024):value.update(block)
 return value.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--hash-files',action='store_true');args=p.parse_args()
 prior_path=ROOT/'teacher_cache_manifest.json';prior=json.loads(prior_path.read_text()) if prior_path.exists() else {}
 previous_files={r['path']:r for group in prior.get('real_teachers',[]) for r in group.get('files',[])}
 previous_files.update({r['path']:r for r in prior.get('generated_targets',{}).get('file_inventory',[])})
 def inventory(path):
  stat=path.stat();name=str(path.relative_to(ROOT));old=previous_files.get(name,{})
  unchanged=old.get('bytes')==stat.st_size and old.get('mtime_ns')==stat.st_mtime_ns and 'sha256' in old
  return {'path':name,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':old['sha256'] if unchanged else sha(path),'reused_prior_content_hash_if_unchanged':unchanged}
 manifest={'updated_UTC':utc(),'scope':'v3 only; old caches/results untouched','data':json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256'],'C0':json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256'],'real_teachers':[],'generated_targets':{},'online_current_teachers':'DINOv2 registers B14 and DA3 stage0 ViTG14; no future teacher online','hash_policy':'all shard content SHA256, reuse only unchanged size+mtime records' if args.hash_files else 'identity/size inventory; per-frame RGB and identity rechecked by every cache read'}
 for identity_path in sorted((BASE/'cache').glob('*/*/identity.json')):
  files=sorted(identity_path.parent.glob('*.pt'));row={'directory':str(identity_path.parent.relative_to(ROOT)),'identity':json.loads(identity_path.read_text()),'shards':len(files),'bytes':sum(x.stat().st_size for x in files),'train_shards':sum(x.name.startswith('train_') for x in files),'validation_shards':sum(x.name.startswith('validation_') for x in files)}
  if args.hash_files:row['files']=[inventory(x) for x in files]
  manifest['real_teachers'].append(row)
 files=sorted((BASE/'outputs/svam_targets').glob('case*/*.pt'));manifest['generated_targets']={'directory':'alignment/v3/outputs/svam_targets','cases':330,'train_clips':300,'train_episodes':271,'validation_clips':30,'validation_episodes':10,'plan_hash':json.loads((BASE/'svam_corpus_plan.json').read_text())['identity_sha256'],'files':len(files),'bytes':sum(x.stat().st_size for x in files),'target_source':'self-generated C0 video only; current-reference targets from current RGB','frozen_hidden_cache':'one layer, one step,330 fixed frozen-C0 cases; no changing-backbone hidden cache','cache_key_fields':['C0','runtime_source/preprocess','fixed case and split','current RGB SHA256','instruction','initial noise SHA256','sampling precision/steps']}
 if args.hash_files:manifest['generated_targets']['file_inventory']=[inventory(x) for x in files]
 manifest['teacher_source_sha256']={str(x.relative_to(ROOT)):sha(x) for x in [BASE/'teachers.py',ROOT/'alignment/src/teachers.py']}
 prior_weights={r['path']:r for r in prior.get('teacher_weights',[])}
 prior_time=datetime.fromisoformat(prior['updated_UTC']).timestamp() if prior.get('updated_UTC') else 0
 weight_files=[]
 for relative in ['facebook/dinov2-with-registers-base','facebook/dinov3-vitb16-pretrain-lvd1689m','depth-anything/DA3NESTED-GIANT-LARGE']:
  asset=ROOT/'alignment/assets'/relative
  for x in sorted(asset.rglob('*.safetensors')):
   if x.is_file():
    relative_name=str(x.relative_to(ROOT));stat=x.stat();old=prior_weights.get(relative_name,{})
    unchanged=old.get('bytes')==stat.st_size and stat.st_mtime<=prior_time and 'sha256' in old
    weight_files.append({'path':relative_name,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':old['sha256'] if unchanged else sha(x),'reused_prior_content_hash_if_unchanged':unchanged})
 manifest['teacher_weights']=weight_files
 write(ROOT/'teacher_cache_manifest.json',manifest);print('Teacher cache manifest:',sum(x['bytes'] for x in manifest['real_teachers']),'real-frame bytes;',manifest['generated_targets']['bytes'],'generated corpus bytes')
if __name__=='__main__':main()
