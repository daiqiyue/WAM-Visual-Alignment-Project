"""Show predetermined examples, including a native near-black failure, without filtering."""
from .common import *
import torch,numpy as np
from PIL import Image,ImageDraw
from .data import ExpandedWindows
from run_diagnostic import mp4

def main():
 out=BASE/'outputs/gallery';out.mkdir(exist_ok=True);plan=json.loads((BASE/'svam_corpus_plan.json').read_text());data=ExpandedWindows('train');cases=[0,10,20];clips=[]
 for i in cases:
  payload=torch.load(BASE/f'outputs/svam_targets/case{i:04d}/generated.pt',map_location='cpu',weights_only=False);item=data.at(plan['train'][i]);reference=np.concatenate([payload['current'],item['future_rgb']]);clips.append((payload['generated'],reference))
 frames=[]
 for t in range(5):
  sheet=Image.new('RGB',(896,3*256+28),'white');draw=ImageDraw.Draw(sheet);draw.text((8,5),f'C0 future prediction | RGB offset {2*t} | generated left, recorded reference right',fill='black')
  for row,(i,(generated,reference)) in enumerate(zip(cases,clips)):
   y=28+row*256;draw.text((8,y+3),f'Predeclared case{i:02d} task{plan["train"][i]["task_index"]} {plan["train"][i]["stage"]}; each half: external | wrist',fill='black');sheet.paste(Image.fromarray(np.concatenate([generated[t],reference[t]],axis=1)),(0,y+28))
  frames.append(np.array(sheet))
 mp4(out/'C0_three_predeclared_cases.mp4',frames,2);Image.fromarray(frames[-1]).save(out/'C0_three_predeclared_cases_lastframe.png')
 write(out/'manifest.json',{'cases':cases,'rule':'fixed corpus indices0,10,20; includes case10 with near-black intermediate frames','video_kind':'Cosmos generated future left; recorded future right for review only','condition':'current image and language only, no recorded actions or future RGB','native_horizon':'5 sampled RGB frames, original data offsets0,2,4,6,8; nominal0.4s after no-op removal, not full task rollout','all30_case_sheets':'alignment/v3/outputs/svam_targets/case0000..0029/contact_sheet.png','no_quality_selection':True})
 print(out/'C0_three_predeclared_cases.mp4')
if __name__=='__main__':main()
