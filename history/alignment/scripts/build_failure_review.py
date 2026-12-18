"""Predeclared first seed0 Plus failure per arm, from real simulator videos."""
import json
from pathlib import Path

import cv2
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]


def main():
    protocol=json.loads((ROOT/'alignment/formal_protocol.json').read_text())
    out=ROOT/'alignment/outputs/formal_failure_review';out.mkdir(exist_ok=True)
    selected=[]
    for mode in protocol['references']+protocol['methods']:
        folder=ROOT/'alignment/outputs/evaluation'/mode/'seed0/formal_v2/plus_formal'
        if not (folder/'status.json').exists():continue
        status=json.loads((folder/'status.json').read_text())
        failure=next((r for r in status['results'] if r.get('status')=='completed' and r.get('success') is False),None)
        if failure is None:continue
        video=folder/f"taskid{failure['id']:04d}/simulator_rollout.mp4"
        if not video.exists():continue
        cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices=[0,count//4,count//2,3*count//4,count-1]
        canvas=Image.new('RGB',(1600,194),'white');draw=ImageDraw.Draw(canvas)
        draw.text((4,2),f"{mode} seed0, official Long ID{failure['id']}, {failure['category']}, simulator_success=False",fill='black')
        for column,index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read();assert ok
            image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((320,160))
            canvas.paste(image,(320*column,32));draw.text((320*column+4,18),f'frame{index}',fill='black')
        cap.release();dest=out/(mode+'_seed0.png');canvas.save(dest)
        selected.append({'method':mode,'seed':0,'variant_id':failure['id'],'category':failure['category'],'base_task_name':failure['base_task_name'],
                         'termination_reason':failure.get('termination_reason'),'video':str(video.relative_to(ROOT)),'montage':str(dest.relative_to(ROOT)),
                         'sampled_frame_indices':indices,'human_review':'pending'})
    (out/'manifest.json').write_text(json.dumps({'selection_rule':'first completed failure in frozen Plus manifest order, seed0, per arm; no quality-based filtering','selected':selected,'no_training_or_selection_uses_these_frames':True},indent=2)+'\n')
    print('Actual failure montages:',len(selected))


if __name__=='__main__':main()
