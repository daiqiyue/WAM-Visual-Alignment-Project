"""All40 cases and all4 models at six fixed steps, with explicit missing cells."""
from datetime import datetime,timezone
import csv
import json
import os
from pathlib import Path
import matplotlib
from PIL import Image,ImageDraw,ImageFont
from v27.evaluation.common import ROOT,EV,read,sha,source_gate
from .common import gate as reporting_gate
ORDER=["old_aug","old_memory","full_aug","full_memory"]
LABELS=["LoRA Aug","LoRA Memory","Full Aug","Full Memory"]
from v21.training_common import completed
from v20.retry1.diagnostics.all_case_videos.extract import video_frames,write_csv

HERE=Path(__file__).resolve().parent
DEST=HERE/'evidence'
STEPS=[0,64,128,192,256,384]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    reporting_gate()
    training,old,source=source_gate();summary=read(EV/'summary.json');completed(summary['CPU_job'])
    assert summary['new_valid_trials']==80 and summary['reused_valid_trials']==80
    assert summary['evaluation_source_sha256']==source['identity_sha256']
    for p,s in summary['metadata_sha256'].items():assert sha(p)==s
    rows=list(csv.DictReader((EV/'by_case.csv').open()))
    values={(r['setting'],r['case_id']):r for r in rows};assert len(values)==160
    pairs=list(csv.DictReader((EV/'paired_cases.csv').open()));comparisons={(r['control'],r['case_id']):r for r in pairs if r['method']=='full_memory' and r['control'] in ['full_aug','old_memory']};assert len(comparisons)==80
    folder=DEST/f'video_sheets_CPU_{os.environ["SLURM_JOB_ID"]}';folder.mkdir(exist_ok=False)
    fontpath=Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font=ImageFont.truetype(str(fontpath),20);small=ImageFont.truetype(str(fontpath),17)
    figures=[];frames=[]
    for case in old['evaluation_cases']:
        pa=comparisons['full_aug',case['case_id']];pm=comparisons['old_memory',case['case_id']]
        assert all(p['initial_physics_exact']==p['initial_input_exact']=='True' for p in [pa,pm])
        sheet=Image.new('RGB',(3240,1346),'white');draw=ImageDraw.Draw(sheet)
        draw.text((12,8),f"{case['case_id']} | {case['category']} | T{case['task_index']} | Full Memory vs full Aug: {pa['comparison']} | vs LoRA Memory: {pm['comparison']}",font=font,fill='black')
        draw.text((12,38),'All40 fixed cases; native policy observations/physics, no intervention. Paired starts/noise rules; later states diverge.',font=small,fill='black')
        draw.text((12,64),'Fixed pre-action0/64/128/192/256/384; missing after termination stays blank. Images do not prove a failure cause.',font=small,fill='black')
        for number,(setting,label) in enumerate(zip(ORDER,LABELS)):
            row=values[setting,case['case_id']];meta=read(row['metadata'])
            assert meta['success']==(row['success']=='True') and meta['steps']==int(row['steps'])
            count,selected=video_frames(row,STEPS);top=106+306*number;video_sha=sha(row['video'])
            draw.text((8,top+12),LABELS[number],font=small,fill='black')
            draw.text((8,top+44),'SUCCESS' if meta['success'] else 'FAILURE',font=small,fill='#14612e' if meta['success'] else '#a62929')
            draw.text((8,top+74),f'{count} steps',font=small,fill='black')
            for column,index in enumerate(STEPS):
                left=155+512*column
                if index in selected:sheet.paste(Image.fromarray(selected[index]),(left,top));caption=f'step {index}'
                else:draw.rectangle([left,top,left+511,top+255],fill='#eee');caption=f'step {index}: unavailable'
                draw.text((left+4,top+262),caption,font=small,fill='black')
                frames.append(dict(case_id=case['case_id'],setting=setting,success=meta['success'],steps=count,
                    requested_preaction=index,available=index in selected,video=row['video'],video_sha256=video_sha))
        out=folder/(case['case_id']+'.png');sheet.save(out)
        figures.append(dict(case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
            versus_augmentation=pa['comparison'],versus_Memory=pm['comparison'],figure=str(out),sha256=sha(out)))
        print(figures[-1],flush=True)
    assert len(figures)==40 and len(frames)==960
    write_csv(DEST/'video_frames.csv',frames);write_csv(DEST/'video_figures.csv',figures)
    result=dict(state='completed_all40_CPU_sheets_actual_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        figures=figures,source_summary_sha256=sha(EV/'summary.json'),evaluation_source_sha256=source['identity_sha256'],
        source_code_sha256=sha(Path(__file__)),requested_frame_cells=960,available_frame_cells=sum(r['available'] for r in frames),
        no_case_outcome_selection=True,new_GPU_jobs=0,new_rollouts=0,AI_views=0,human_reviews=0,full_video_playbacks=0,
        limitation='Sparse samples; actual AI viewing must be separately recorded, never inferred from file creation',goal_achieved=False)
    with (DEST/'videos_summary.json').open('x') as f:json.dump(result,f,indent=2)

if __name__=='__main__':main()
