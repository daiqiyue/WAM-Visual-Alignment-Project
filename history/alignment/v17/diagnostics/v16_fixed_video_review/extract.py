"""CPU extraction of fixed existing v16 videos; no simulator, model, or new rollout."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
import matplotlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=json.loads((HERE/'plan.json').read_text())
    for name,value in plan['sources'].items():assert sha(ROOT/name)==value,name
    assert sha(ROOT/'alignment/v16/evaluation/summary.json')==plan['primary_summary_sha256']
    target=HERE/'summary.json';assert not target.exists()
    storage=json.loads((ROOT/'alignment/v6/storage.json').read_text());dest=Path(storage['assets_root'])/'figures/v17_v16_fixed_video_review/attempt0';dest.mkdir(parents=True,exist_ok=False)
    fontfile=Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font=ImageFont.truetype(str(fontfile),24);small=ImageFont.truetype(str(fontfile),18)
    tables=[];figures=[]
    for case in plan['cases']:
        sheet=Image.new('RGB',(2700,770),'white');draw=ImageDraw.Draw(sheet)
        draw.text((18,10),case['case_id']+' | '+case['role']+' | task '+str(case['task_index']),font=font,fill='black')
        draw.text((18,44),'Existing seed0 videos; external | wrist; recorded observations precede actions. Start paired; later states diverge.',font=small,fill='black')
        for row,model in enumerate(case['models']):
            video=Path(model['video']);assert sha(video)==model['video_sha256']
            reader=imageio.get_reader(str(video));n=reader.count_frames();assert n==model['steps']
            requested=plan['fixed_steps']+[n-1]
            try:
                top=95+row*325
                label='Aug only' if model['model']=='native_official_aug' else '+ Memory'
                draw.text((18,top+20),label,font=small,fill='black')
                draw.text((18,top+50),'SUCCESS' if model['success'] else 'FAILURE',font=small,fill='#14612e' if model['success'] else '#a62929')
                draw.text((18,top+80),str(n)+' steps',font=small,fill='black')
                for col,index in enumerate(requested):
                    left=140+col*512
                    if index<n:
                        frame=reader.get_data(index);assert frame.shape==(256,512,3)
                        sheet.paste(Image.fromarray(frame),(left,top))
                        caption=('last: ' if col==len(requested)-1 else 'step ')+str(index)
                    else:
                        draw.rectangle([left,top,left+511,top+255],fill='#eeeeee');caption=f'step {index}: after termination'
                    draw.text((left+4,top+264),caption,font=small,fill='black')
                    tables.append(dict(case_id=case['case_id'],role=case['role'],model=model['model'],source_video=str(video),source_video_sha256=model['video_sha256'],success=model['success'],steps=n,requested_frame=index,available=index<n,last_pre_action=col==len(requested)-1))
            finally:reader.close()
        output=dest/(case['case_id']+'.png');sheet.save(output)
        figures.append(dict(case_id=case['case_id'],role=case['role'],figure=str(output),sha256=sha(output)))
        print(json.dumps(figures[-1]),flush=True)
    with (HERE/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
    result=dict(status='completed_CPU_existing_video_extraction',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_plan_sha256=sha(HERE/'plan.json'),figures=figures,new_GPU_jobs=0,new_rollouts=0,human_reviews=0,AI_visual_review='pending actual inspection',
        limitations='Outcome-selected diagnostics: all gains/losses and all common background failures, never performance denominators or a causal same-state intervention. Last frame is pre-action, not guaranteed terminal observation.')
    target.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
