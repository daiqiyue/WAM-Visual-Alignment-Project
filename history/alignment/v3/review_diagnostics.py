from .common import *
import numpy as np,torch
from PIL import Image,ImageDraw
from .data import ExpandedWindows

out=BASE/'outputs/svam_diagnostic_review';out.mkdir(parents=True,exist_ok=True)
data=ExpandedWindows('train');plan=json.loads((BASE/'svam_corpus_plan.json').read_text());rows=[]
for page in range(6):
 sheet=Image.new('RGB',(900,5*140+35),'white');draw=ImageDraw.Draw(sheet)
 draw.text((200,5),'current | generated+0.4s | recorded+0.4s (both views each)',fill='black')
 for j in range(5):
  i=page*5+j;spec=plan['train'][i];p=BASE/f'outputs/svam_targets/case{i:04d}/generated.pt';payload=torch.load(p,map_location='cpu',weights_only=False)
  item=data.at(spec);current=payload['current'][0];prediction=payload['generated'];reference=item['future_rgb'][-1]
  row={'case':i,'task':spec['task_index'],'stage':spec['stage'],'sample':item['key'],'generated_motion_mean_abs':float(np.abs(prediction[-1].astype(float)-prediction[0]).mean()),'recorded_motion_mean_abs':float(np.abs(reference.astype(float)-current).mean()),'first_vs_final_trajectory_feature_error':payload['first_vs20_feature_max_abs'],'review':'pending_agent_visual_inspection','GT_only_review_not_teacher':True}
  rows.append(row);y=35+j*140
  draw.text((4,y+5),f"case{i:02d} task{spec['task_index']} {spec['stage']}",fill='black');draw.text((4,y+28),f"motion pred {row['generated_motion_mean_abs']:.1f}",fill='black');draw.text((4,y+48),f"motion real {row['recorded_motion_mean_abs']:.1f}",fill='black')
  for col,frame in enumerate([current,prediction[-1],reference]):sheet.paste(Image.fromarray(frame).resize((224,112)),(200+col*228,y))
 sheet.save(out/f'page{page}.png')
write(out/'manifest.json',{'all30_predeclared_cases_kept':True,'quality_selection':False,'scope':'nominal0.4s, unconditioned on GT actions; a different future is not automatically physically invalid','cases':rows})
print('Built six overview pages for ALL30 cases')
