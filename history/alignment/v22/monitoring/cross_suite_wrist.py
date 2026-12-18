"""CPU decoded-frame approximation, all ten sensors; no raw-pixel or cause claim."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=read(HERE/'cross_suite_wrist_plan.json');assert sha(__file__)==plan['script_sha256']
    assert sha(ROOT/'alignment/v21/evaluation/by_case.csv')==plan['reference_table_sha256']
    assert sha(HERE/'clean_OOD_start_vectors/by_case.csv')==plan['cross_suite_table_sha256']
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    import matplotlib
    out=HERE/'cross_suite_wrist_outputs';out.mkdir(exist_ok=False)
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v22_action_gradient_weighting'/f'cross_suite_wrist_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    table=list(csv.DictReader((ROOT/'alignment/v21/evaluation/by_case.csv').open()))
    table={r['case_id']:r for r in table if r['setting']=='new_aug'}
    font=ImageFont.truetype(str(Path(matplotlib.__file__).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'),18)
    sheet=Image.new('RGB',(1040,3010),'white');draw=ImageDraw.Draw(sheet)
    draw.text((12,8),'All10 sensor cases: decoded MP4 first wrists. Lossy approximation; raw input equality from hashes.',font=font,fill='black')
    draw.text((270,35),'Clean decoded wrist',font=font,fill='black');draw.text((526,35),'Plus decoded wrist',font=font,fill='black');draw.text((782,35),'|difference| x8',font=font,fill='black')
    rows=[]
    for number,item in enumerate(plan['cases']):
        frames=[];videos=[]
        for key in ['clean_case_id','OOD_case_id']:
            video=table[item[key]]['video'];reader=imageio.get_reader(video,format='ffmpeg',input_params=['-threads','1'])
            try:frame=reader.get_data(0)
            finally:reader.close()
            assert frame.shape==(256,512,3);frames.append(frame[:,256:]);videos.append(video)
        delta=np.abs(frames[0].astype(np.int16)-frames[1].astype(np.int16))
        row=dict(case_id=item['OOD_case_id'],task_index=item['task_index'],raw_first_wrist_sha_equal=item['wrist_RGB_sha_equal']=='True',
            decoded_wrist_MAE=float(delta.mean()),decoded_wrist_RMS=float(np.sqrt(np.mean(delta.astype(np.float64)**2))),
            decoded_fraction_channels_gt8=float(np.mean(delta>8)),decoded_max_abs=int(delta.max()),
            clean_video=videos[0],Plus_video=videos[1],clean_video_sha256=sha(videos[0]),Plus_video_sha256=sha(videos[1]))
        rows.append(row);top=80+number*290
        draw.text((10,top+20),item['OOD_case_id'],font=font,fill='black')
        draw.text((10,top+50),'raw hashes '+('equal' if row['raw_first_wrist_sha_equal'] else 'DIFFER'),font=font,fill='black')
        draw.text((10,top+80),f'decoded MAE {row["decoded_wrist_MAE"]:.4f}',font=font,fill='black')
        for column,frame in enumerate(frames+[np.clip(delta*8,0,255).astype(np.uint8)]):sheet.paste(Image.fromarray(frame),(260+column*256,top))
    assert len(rows)==10 and 'torch' not in sys.modules
    sheet_path=destination/'all10_decoded_first_wrists.png';sheet.save(sheet_path)
    with (out/'by_case.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    groups=[]
    for same in [True,False]:
        subset=[r for r in rows if r['raw_first_wrist_sha_equal']==same]
        groups.append(dict(raw_hash_equal=same,cases=len(subset),decoded_MAE_min=min(r['decoded_wrist_MAE'] for r in subset),
            decoded_MAE_mean=float(np.mean([r['decoded_wrist_MAE'] for r in subset])),decoded_MAE_max=max(r['decoded_wrist_MAE'] for r in subset)))
    result=dict(state='completed_CPU_all10_decoded_initial_wrist_comparison',CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=sha(HERE/'cross_suite_wrist_plan.json'),groups=groups,figure=str(sheet_path),figure_sha256=sha(sheet_path),
        official_source_finding='Pinned Plus env_wrapper.step/reset explicitly corrupt agentview_image only; no explicit wrist noise in those paths',
        limits='Raw wrist arrays were not retained. Lossy video compression changes decoded pixels even when raw hashes match; decoded MAE cannot recover exact raw differences or identify their cause. '
               'All4 raw-mismatching sensor cases are Kitchen scenes; no causal claim from this association. No benchmark/model/augmentation correction inferred.',
        AI_image_review='pending actual inspection',human_reviews=0,new_GPU_jobs=0,new_rollouts=0,new_success_rate=None,goal_achieved=False)
    with (out/'summary.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
