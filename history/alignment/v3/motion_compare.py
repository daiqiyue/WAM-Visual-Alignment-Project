"""All ten predetermined moving cases, same sampling/noise, including failures."""
from .common import *
from PIL import Image,ImageDraw
import numpy as np
from run_diagnostic import mp4

def main():
 protocol=json.loads((ROOT/'motion_diagnostic_protocol_v3.json').read_text());out=BASE/'outputs/motion_comparison';out.mkdir(exist_ok=True)
 modes=['frozen_video_baseline','continued_baseline','robustwam_cosmos','agra_cosmos'];rows=[]
 for case in [r['case'] for r in protocol['primary_cases']]:
  source={mode:Image.open(BASE/'outputs/post_training'/mode/'step5000'/f'video_case{case:02d}/contact_sheet.png').convert('RGB') for mode in modes}
  sheet=Image.new('RGB',(2240,5*248),'white');draw=ImageDraw.Draw(sheet)
  for row,mode in enumerate(modes+['recorded_future']):
   draw.text((8,row*248+4),('C0 video (action-only trained)' if mode=='frozen_video_baseline' else mode)+f'; fixed motion case{case}; RGB offsets0,2,4,6,8',fill='black')
   src=source['frozen_video_baseline'] if mode=='recorded_future' else source[mode];region=src.crop((0,272 if mode=='recorded_future' else 24,2240,496 if mode=='recorded_future' else 248));sheet.paste(region,(0,row*248+24))
  sheet.save(out/f'case{case:02d}_all_methods.png')
  frames=[]
  for t in range(5):
   frame=Image.new('RGB',(3*448,2*248),'white');draw=ImageDraw.Draw(frame)
   for j,mode in enumerate(modes+['recorded_future']):
    x=j%3*448;y=j//3*248;draw.text((x+4,y+4),('C0' if mode=='frozen_video_baseline' else mode)+f' RGB offset{2*t}',fill='black');frame.paste(sheet.crop((t*448,j*248+24,(t+1)*448,j*248+248)),(x,y+24))
   frames.append(np.array(frame))
  mp4(out/f'case{case:02d}_all_methods.mp4',frames,2);rows.append({'case':case,'sheet':str((out/f'case{case:02d}_all_methods.png').relative_to(ROOT)),'video':str((out/f'case{case:02d}_all_methods.mp4').relative_to(ROOT))})
 write(out/'manifest.json',{'motion_protocol':protocol['identity_sha256'],'all10_predeclared_moving_cases':rows,'sampling':'same fixed initial noise and20-step native sampler; current images/language only, no GT actions','GT_row':'review only','not_closed_loop_rollouts':True,'S_VAM_video':'frozen, therefore identical C0 video weights; action use evaluated separately','all30_generated_cases_still_retained':True});print('Compared all10 fixed motion cases')
if __name__=='__main__':main()
