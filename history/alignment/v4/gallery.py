from .common import *
import csv,math
import numpy as np
import av
from PIL import Image,ImageDraw

def frames(path,wanted):
 selected={};last=None;count=0
 with av.open(str(path)) as container:
  for i,frame in enumerate(container.decode(video=0)):
   if i in wanted:selected[i]=frame.to_ndarray(format='rgb24')
   last=frame;count=i+1
 if last is not None:selected[count-1]=last.to_ndarray(format='rgb24')
 assert count
 return selected,count
def main():
 verify_v3();plan=json.loads((BASE/'plan.json').read_text());out=BASE/'review_gallery';out.mkdir(exist_ok=True);manifest=[];protocol=json.loads((ROOT/'final_protocol_v3.json').read_text())
 for k,row in enumerate(plan['case_review']['selected_cases']):
  paths=[('AGRA',ROOT/row['AGRA_video']),(row['baseline'],ROOT/row['baseline_video'])]
  if row['review_kind']=='common_background_failure':
   paths.append(('frozen',ROOT/row['AGRA_video'].replace('/agra_cosmos/','/frozen_video_baseline/')))
  sampled=[frames(p,{0,8,32,64,128,192,256,384}) for _,p in paths];n=len(paths);sheet=Image.new('RGB',(1344,3*n*244+94),'white');draw=ImageDraw.Draw(sheet)
  draw.text((6,4),f"review{k:02d} {row['review_id']} {row['category']}",fill='black');draw.text((6,22),row['base_task_name'],fill='black');draw.text((6,40),'Times are policy-step indices; after termination repeats last frame. Not same-state invariance after action divergence.',fill='black')
  for j in range(9):
   x=j%3*448;y=70+j//3*n*244
   for m,((name,path),(images,count)) in enumerate(zip(paths,sampled)):
    target=[0,8,32,64,128,192,256,384,count-1][j];target=min(target,count-1);assert target in images
    image=Image.fromarray(images[target]).resize((448,224));sheet.paste(image,(x,y+m*244+20));draw.text((x+3,y+m*244+3),f'{name} step{target}'+(' [terminated]' if target==count-1 else ''),fill='black')
  path=out/f'review{k:02d}.png';sheet.save(path)
  row_out={**row,'review_index':k,'sheet':str(path.relative_to(ROOT)),'sampling_steps':[0,8,32,64,128,192,256,384,'last'],'frames_per_policy':[count for _,count in sampled],'semantic_stage':'not_automatically_assigned','human_review':'not_done'}
  # Initial visibility comparison uses verified paired init0 only, not later divergent trajectories.
  if row['review_kind']=='common_background_failure':
   ci=next(i for i,p in enumerate(protocol['clean']) if p['base_task_name']==row['base_task_name'] and p['init_state_id']==0)
   clean=V3/'outputs/formal_evaluation/agra_cosmos'/f"seed{row['training_seed']}/attempt0/clean/case{ci:03d}/simulator_rollout.mp4";ims,_=frames(clean,{0});pair=Image.new('RGB',(896,252),'white');pair.paste(Image.fromarray(ims[0]).resize((448,224)),(0,28));pair.paste(Image.fromarray(sampled[0][0][0]).resize((448,224)),(448,28));d=ImageDraw.Draw(pair);d.text((4,5),'paired clean init0',fill='black');d.text((452,5),'background variant, same verified physical init',fill='black');v=out/f'visibility{k:02d}.png';pair.save(v);row_out['initial_visibility_sheet']=str(v.relative_to(ROOT))
  manifest.append(row_out);write(out/'manifest.json',{'created_UTC':utc(),'selection_plan':plan['identity_sha256'],'reviews':manifest,'agent_assisted_not_human':True});print('Gallery',k,row['review_id'],flush=True)
if __name__=='__main__':main()
