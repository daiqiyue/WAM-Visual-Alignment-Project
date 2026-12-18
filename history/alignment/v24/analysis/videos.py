"""All40 three-row sheets from existing videos; fixed frames, no outcome selection."""
import csv
import datetime
import json
import os
from pathlib import Path
from .common import HERE,ROOT,EVAL,read,sha,actual_control
from v20.retry1.diagnostics.all_case_videos.extract import video_frames,write_csv


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan,summary=actual_control()
    rows=list(csv.DictReader((EVAL/'by_case.csv').open()));values={(r['setting'],r['case_id']):r for r in rows}
    assert len(rows)==len(values)==120
    pairs=list(csv.DictReader((EVAL/'paired_cases.csv').open()))
    comparisons={(r['control'],r['case_id']):r for r in pairs};assert len(comparisons)==80
    import matplotlib
    from PIL import Image,ImageDraw,ImageFont
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v24_matched_velocity_consistency'/f'all_case_videos_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    fontpath=Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font=ImageFont.truetype(str(fontpath),23);small=ImageFont.truetype(str(fontpath),18)
    frames,figures=[],[]
    for case in plan['cases']:
        vsaug=comparisons['background_aug',case['case_id']];vsmem=comparisons['uniform_memory',case['case_id']]
        assert all(p['initial_physics_exact']==p['initial_input_exact']=='True' for p in [vsaug,vsmem])
        sheet=Image.new('RGB',(2720,1080),'white');draw=ImageDraw.Draw(sheet)
        draw.text((15,8),f"{case['case_id']} | {case['category']} | T{case['task_index']} | velocity vs aug: {vsaug['comparison']} | vs uniform: {vsmem['comparison']}",font=font,fill='black')
        draw.text((15,40),'All40 cases unfiltered. Same initial physics/inputs and RNG rules; later states diverge. External | wrist.',font=small,fill='black')
        draw.text((15,67),'Fixed0/128/256/384/last pre-action frames; last not guaranteed terminal. Post-termination cells blank.',font=small,fill='black')
        for number,model in enumerate(plan['models']):
            row=values[model['setting'],case['case_id']];meta=read(row['metadata'])
            assert row['task_index']==str(case['task_index']) and row['category']==case['category']
            assert meta['success']==(row['success']=='True') and meta['steps']==int(row['steps'])
            count,selected=video_frames(row,plan['fixed_steps']);video_sha=sha(row['video']);top=110+315*number
            draw.text((10,top+15),model['label'],font=small,fill='black')
            draw.text((10,top+50),'SUCCESS' if meta['success'] else 'FAILURE',font=small,fill='#14612e' if meta['success'] else '#a62929')
            draw.text((10,top+80),f'{count} steps',font=small,fill='black')
            for column,index in enumerate(plan['fixed_steps']+[count-1]):
                left=155+column*512
                if index in selected:
                    sheet.paste(Image.fromarray(selected[index]),(left,top));caption=('last: ' if column==4 else 'step ')+str(index)
                else:
                    draw.rectangle([left,top,left+511,top+255],fill='#eeeeee');caption=f'step {index}: after termination'
                draw.text((left+4,top+264),caption,font=small,fill='black')
                frames.append(dict(case_id=case['case_id'],setting=model['setting'],category=case['category'],
                    velocity_vs_aug=vsaug['comparison'],velocity_vs_uniform=vsmem['comparison'],video=row['video'],video_sha256=video_sha,
                    success=meta['success'],steps=count,requested_frame=index,available=index in selected,last_pre_action=column==4))
        output=destination/(case['case_id']+'.png');sheet.save(output)
        figures.append(dict(case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
            velocity_vs_aug=vsaug['comparison'],velocity_vs_uniform=vsmem['comparison'],figure=str(output),sha256=sha(output)))
        print(json.dumps(figures[-1]),flush=True)
    assert len(frames)==600 and len(figures)==40
    write_csv(HERE/'frames.csv',frames);write_csv(HERE/'video_figures.csv',figures)
    result=dict(state='completed_CPU_all40_three_setting_video_extraction',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],
        source_summary_sha256=sha(EVAL/'summary.json'),source_by_case_sha256=sha(EVAL/'by_case.csv'),figures=figures,
        videos=120,new_GPU_jobs=0,new_rollouts=0,human_reviews=0,AI_visual_review='pending actual inspection',
        limits='All cases, all models; sparse pre-action frames may miss events. No human/full-playback/same-state causal intervention claim.',goal_achieved=False)
    with (HERE/'videos_summary.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='figures'},indent=2))


if __name__=='__main__':main()
