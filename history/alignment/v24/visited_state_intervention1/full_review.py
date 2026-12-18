"""All four smoke cases, fixed physical/current-input video samples; CPU only."""
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .common import HERE,gate,read,sha,digest,write_new


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read(HERE/'evidence/full_video_review_plan.json')
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert sha(HERE/'full_review.py')==plan['source_sha256']
    assert read(HERE/'evidence/CPU_full_admission.json')['passed']
    import matplotlib
    font=ImageFont.truetype(str(Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'),19)
    folder=HERE/'evidence/full_video_sheets';folder.mkdir(exist_ok=False)
    summaries=[]
    for setting in plan['settings']:
        for task_index in range(10):
            for condition in plan['conditions']:
                source=HERE/'outputs'/setting/f'task{task_index:02d}'/condition
                result=read(source/'result.json');assert result['state']=='completed_conditional_development_rollout'
                title=f'{setting} / {condition}: task{task_index}, branch128, success={result["success"]}, end={result["absolute_steps"]}'
                sheet=Image.new('RGB',(1740,700),'white');draw=ImageDraw.Draw(sheet)
                draw.text((10,8),title,font=font,fill='black')
                draw.text((10,36),'Actual physical suffix at20FPS / actual policy replan inputs at2.5FPS. Last image is pre-action, not terminal.',font=font,fill='black')
                observations=[]
                for row,(name,spacing,expected) in enumerate([
                    ('physical_OOD_suffix.mp4',1,result['absolute_steps']-128),
                    ('actual_replan_inputs.mp4',8,result['new_policy_calls'])]):
                    cap=cv2.VideoCapture(str(source/name));assert cap.isOpened()
                    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert count==expected,(name,count,expected)
                    indices=[0,64//spacing,count-1]
                    y=90+row*300
                    draw.text((5,y+10),'Physical OOD' if row==0 else 'Policy input',font=font,fill='black')
                    for col,index in enumerate(indices):
                        x=180+col*512
                        if index>=count:
                            draw.text((x,y+100),'unavailable',font=font,fill='black')
                            observations.append(dict(video=name,requested_frame=index,available=False));continue
                        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read();assert ok
                        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);assert rgb.shape==(256,512,3)
                        sheet.paste(Image.fromarray(rgb),(x,y))
                        draw.text((x,y+260),f'pre-action absolute{128+spacing*index} / frame{index}',font=font,fill='black')
                        observations.append(dict(video=name,frame=index,absolute_preaction=128+spacing*index,available=True))
                    cap.release()
                output=folder/f'{setting}_task{task_index:02d}_{condition}.png';sheet.save(output)
                summaries.append(dict(setting=setting,condition=condition,figure=str(output.resolve()),figure_sha256=sha(output),frames=observations,actual_AI_view='pending',human_reviews=0))
    write_new(HERE/'evidence/CPU_full_video_sheets.json',dict(state='completed_all40_fixed_sheets_AI_view_pending',
        review_plan_sha256=plan['identity_sha256'],figures=summaries,human_reviews=0,full_video_playbacks=0))
    print(dict(fixed_figures=len(summaries),state='completed_CPU_sheets_AI_view_pending'))


if __name__=='__main__':main()
