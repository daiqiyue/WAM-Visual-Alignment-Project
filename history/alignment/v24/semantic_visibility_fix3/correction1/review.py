"""Review every input-affected corrected trial using fixed physical/replan samples."""
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .common import HERE,gate,read,sha,write_new


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=gate();assert read(HERE/'evidence/admission.json')['passed']
    import matplotlib
    font=ImageFont.truetype(str(Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'),19)
    out=HERE/'evidence/video_sheets';out.mkdir(exist_ok=False);figures=[]
    for case in plan['cases']:
        setting,task=case['setting'],case['task_index'];source=HERE/'outputs'/setting/f'task{task:02d}'/'canonical_current'
        r=read(source/'result.json');assert r['state']=='completed_conditional_development_rollout'
        sheet=Image.new('RGB',(1740,700),'white');draw=ImageDraw.Draw(sheet)
        draw.text((10,8),f'{setting}, task{task}, corrected current image, success={r["success"]}, end={r["absolute_steps"]}',font=font,fill='black')
        draw.text((10,36),'All corrected trials, fixed samples. Task semantic visibility retained. Last frame is pre-action, not terminal.',font=font,fill='black')
        frames=[]
        for row,(name,spacing,expected) in enumerate([('physical_OOD_suffix.mp4',1,r['absolute_steps']-128),('actual_replan_inputs.mp4',8,r['new_policy_calls'])]):
            capture=cv2.VideoCapture(str(source/name));assert capture.isOpened()
            count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));assert count==expected
            top=90+300*row;draw.text((5,top+8),'Physical OOD' if row==0 else 'Policy input',font=font,fill='black')
            for col,index in enumerate([0,64//spacing,count-1]):
                left=180+512*col
                if index>=count:
                    draw.text((left,top+100),'unavailable',font=font,fill='black');frames.append(dict(video=name,frame=index,available=False));continue
                capture.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=capture.read();assert ok
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);assert rgb.shape==(256,512,3)
                sheet.paste(Image.fromarray(rgb),(left,top));draw.text((left,top+260),f'pre-action{128+index*spacing}',font=font,fill='black')
                frames.append(dict(video=name,frame=index,preaction=128+index*spacing,available=True))
            capture.release()
        figure=out/f'{setting}_task{task:02d}_corrected.png';sheet.save(figure)
        figures.append(dict(setting=setting,task_index=task,figure=str(figure.resolve()),sha256=sha(figure),frames=frames))
    write_new(HERE/'evidence/CPU_video_sheets.json',dict(state='completed_all_affected_trial_fixed_sheets_AI_view_pending',figures=figures,human_reviews=0,full_video_playbacks=0))
    print(dict(fixed_figures=len(figures),AI_review='pending actual viewing'))


if __name__=='__main__':main()
