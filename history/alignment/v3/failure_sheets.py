"""Fixed-case temporal sheets; keep semantic/human labels pending until reviewed."""
from .common import *
import av,numpy as np
from PIL import Image,ImageDraw

def main():
 indices=json.loads((ROOT/'failure_review_protocol_v3.json').read_text())['case_indices'];out=BASE/'outputs/failure_review';out.mkdir(exist_ok=True);manifest=[]
 for p in sorted((BASE/'outputs/evaluation').glob('*/*/status.json')):
  status=json.loads(p.read_text())
  if status['status']!='completed' or len(status.get('results',[]))!=20:continue
  if p.parent.name not in ['step5000','frozen5000','C0_reference']:continue
  for i in indices:
   path=p.parent/f'plus/case{i:03d}';metadata=json.loads((path/'metadata.json').read_text());video=path/'simulator_rollout.mp4'
   with av.open(str(video)) as container:frames=[f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
   chosen=np.linspace(0,len(frames)-1,6).astype(int);sheet=Image.new('RGB',(3*448,2*256+48),'white');draw=ImageDraw.Draw(sheet)
   draw.text((8,4),status['mode']+'/'+p.parent.name+f' plus case{i:03d}; success={metadata["success"]}',fill='black');draw.text((8,22),metadata['name'],fill='black')
   for j,index in enumerate(chosen):
    x=j%3*448;y=48+j//3*256;frame=Image.fromarray(frames[index]);frame.thumbnail((448,224));sheet.paste(frame,(x,y+24));draw.text((x+4,y+4),f'encoded frame{index}/{len(frames)-1}',fill='black')
   name=status['mode']+'_'+p.parent.name+f'_case{i:03d}.png';sheet.save(out/name)
   manifest.append({'mode':status['mode'],'run':p.parent.name,'case':i,'success':metadata['success'],'automatic_termination':metadata['termination_reason'],'semantic_label':'not_applicable_success' if metadata['success'] else 'pending','human_review':'pending','agent_review':'pending','sheet':str((out/name).relative_to(ROOT))})
 write(out/'manifest.json',{'fixed_indices':indices,'source':'actual simulator observations, not generated video','cases':manifest});print('Fixed-case review sheets:',len(manifest))
if __name__=='__main__':main()
