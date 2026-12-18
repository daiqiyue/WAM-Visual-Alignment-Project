"""Real-frame teacher temporal similarity, using actual fixed validation cache files."""
from .common import *
import torch
from torch.nn import functional as F

def main():
 torch.set_num_threads(8);split=json.loads((ROOT/'dataset_split_v3.json').read_text());episodes=sorted([r for r in split['episodes'] if r['split']=='validation' and r['length']>=9],key=lambda r:(r['task_index'],r['episode_index']));root=next((BASE/'cache/dino2_patch').glob('*/identity.json')).parent;rows=[]
 for episode in episodes:
  for portion in [.25,.75]:
   t=int((episode['length']-1)*portion)
   if t+2>=episode['length']:continue
   for view in [0,1]:
    def read(frame):return torch.load(root/f'validation_e{episode["episode_index"]}_f{frame}_v{view}.pt',map_location='cpu',weights_only=False)['feature'].float()
    current,future=read(t),read(t+2);cos=F.cosine_similarity(current,future,dim=-1);cutoff=torch.quantile(cos.flatten(),.2)
    rows.append({'episode':episode['episode_index'],'frame':t,'view':view,'repeat_current_future_patch_cosine':float(cos.mean()),'most_changed20pct_patches_repeat_current_cosine':float(cos[cos<=cutoff].mean())})
 write(BASE/'evidence/AGRA_teacher_static_baseline.json',{'validation_episodes':len(episodes),'camera_windows':len(rows),'offsets':[0,2],'teacher':'frozen DINOv2 registers B14,448 input,32_to14 grid','repeat_current_future_patch_cosine':sum(r['repeat_current_future_patch_cosine'] for r in rows)/len(rows),'most_changed20pct_patches_repeat_current_cosine':sum(r['most_changed20pct_patches_repeat_current_cosine'] for r in rows)/len(rows),'changed_region_scope':'teacher-change-ranked analysis only, not a training mask or checkpoint-selection metric','samples':rows});print('AGRA repeat-current future-patch cosine',sum(r['repeat_current_future_patch_cosine'] for r in rows)/len(rows))
if __name__=='__main__':main()
