"""Download only the audited S-VAM teachers, with exact revisions and budget."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase1/scripts'))
from prepare_assets import download_one

inventory=json.loads((ROOT/'alignment/evidence/teacher_inventory.json').read_text())
selected=[]
for repo in inventory:
    if repo['repo_id'] not in ['depth-anything/DA3NESTED-GIANT-LARGE','facebook/dinov2-with-registers-base']:continue
    for file in repo['files']:
        name=file['rfilename']
        if name not in ['config.json','model.safetensors','preprocessor_config.json']:continue
        selected.append({'repo_id':repo['repo_id'],'repo_type':'model','revision':repo['revision'],'file':name,'download_bytes':file['size'],'expected_sha256':file.get('lfs',{}).get('sha256'),'local_path':str(ROOT/'alignment/assets'/repo['repo_id']/name),'status':'planned'})
current=int(subprocess.check_output(['du','-s','--block-size=1',str(ROOT)],text=True).split()[0])
budget={'current_allocated_bytes':current,'teacher_bytes':sum(a['download_bytes'] for a in selected),'checkpoint_and_cache_reservation_bytes':15_000_000_000,'project_limit_less_reserve_bytes':100_000_000_000}
assert current+budget['teacher_bytes']+15_000_000_000<100_000_000_000,budget
manifest={'budget':budget,'assets':selected,'semantic':'DINOv2 ViT-B/14 with four registers; HF conversion of official backbone','geometry':'DA3NESTED-GIANT-LARGE, nested anyview backbone stage 0; use actual configured 3072D rather than assume official example YAML 2048D'}
path=ROOT/'alignment/teacher_asset_manifest.json'
path.write_text(json.dumps(manifest,indent=2)+'\n')
for a in selected:
    download_one(a)
    path.write_text(json.dumps(manifest,indent=2)+'\n')
assert all(a['status']=='verified' for a in selected)
print('Verified teacher bytes:',budget['teacher_bytes'],flush=True)
