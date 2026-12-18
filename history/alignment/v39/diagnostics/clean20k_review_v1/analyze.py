"""Fixed all-ten clean paired video review; no policy or additional rollout."""
from pathlib import Path
import csv
import json
import os
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v39_semantic_bottleneck/diagnostics/clean20k_review_v1'
ARMS=('semantic_control','semantic_theia')

def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for p,expected in plan['sources'].items():assert sha(ROOT/p)==expected,p
    proof=json.loads((ROOT/'alignment/v39/continuation_evaluation_completion.json').read_text())
    assert proof['status']=='completed' and proof['new_valid_rollouts']==80
    assert sha(proof['summary'])==proof['summary_sha256']==plan['evaluation_summary_sha256']
    rows=list(csv.DictReader((ROOT/'alignment/v39/continuation_results/rollouts.csv').open()))
    selected=[r for r in rows if r['category']=='Clean'];assert len(selected)==20
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    measurements=[]
    for task in range(10):
        pair=[next(r for r in selected if r['arm']==arm and int(r['task_index'])==task) for arm in ARMS]
        assert pair[0]['case_id']==pair[1]['case_id']
        states=[np.load(Path(r['metadata']).parent/'initial_sim_state.npy') for r in pair]
        assert np.array_equal(*states)
        sheet=Image.new('RGB',(2560,630),'white');draw=ImageDraw.Draw(sheet)
        action_values=[];models={};titles=[]
        for row,r in enumerate(pair):
            folder=Path(r['metadata']).parent;m=json.loads(Path(r['metadata']).read_text())
            assert m['status']=='completed' and not m['exceptions'] and m['checkpoint_sha256']==r['checkpoint_sha256']
            a=np.load(folder/'actions.npy');assert a.shape==(m['steps'],7) and np.isfinite(a).all();action_values.append(a)
            indices=[min(i,m['steps']-1) for i in plan['frame_indices']]
            reader=imageio.get_reader(r['video']);frames={};count=0
            try:
                for index,frame in enumerate(reader):
                    if index in indices:frames[index]=frame
                    count+=1
            finally:reader.close()
            assert count==m['steps'] and set(indices)<=set(frames)
            for col,index in enumerate(indices):
                image=Image.fromarray(frames[index]);assert image.size==(512,256)
                x,y=col*512,row*290+50;sheet.paste(image,(x,y+34))
                text=f"{r['arm']} | step{index} | "+('SUCCESS' if m['success'] else m['termination_reason'])
                if index!=plan['frame_indices'][col]:text+=' (last saved frame)'
                draw.text((x+4,y+8),text,fill='black')
            titles.append(m['instruction'])
            models[r['arm']]=dict(success=bool(m['success']),steps=m['steps'],termination_reason=m['termination_reason'],
                gripper_switches=int(np.count_nonzero(np.diff(a[:,6]))),
                mean_absolute_action_first6=np.abs(a[:,:6]).mean(0).tolist(),
                first_chunk_action=a[:8].tolist(),source=r,
                source_sha256={name:sha(path) for name,path in dict(metadata=r['metadata'],video=r['video'],actions=folder/'actions.npy').items()})
        assert titles[0]==titles[1]
        draw.text((5,5),f'Task{task}: {titles[0]}',fill='black')
        draw.text((5,24),'External (left), wrist (right). Paired start and RNG rules; later trajectories diverge.',fill='black')
        target=OUTPUT/f'task{task:02d}.png';sheet.save(target)
        first=action_values[1][:8]-action_values[0][:8]
        measurements.append(dict(task_index=task,case_id=pair[0]['case_id'],instruction=titles[0],
            initial_state_exact=True,contact_sheet=str(target),contact_sheet_sha256=sha(target),
            first_chunk_mean_absolute_action_difference_per_component=np.abs(first).mean(0).tolist(),models=models))
    result=dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        pairs=measurements,new_GPU_compute=0,new_training=0,new_rollouts=0,
        scope='All ten existing clean cases and both20k locked policies; no selection by success. Five fixed saved-frame indices with explicit short-video clamping.',
        interpretation='Sparse-frame AI review pending; not a human review or full-video causal analysis. Actions after the first chunk occur at diverged states.')
    write(OUTPUT/'measurements.json',result)
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],measurements=str(OUTPUT/'measurements.json'),measurements_sha256=sha(OUTPUT/'measurements.json'),visual_review='pending_actual_image_inspection',new_GPU_compute=0,new_rollouts=0))
    print(json.dumps(dict(status='completed',pairs=len(measurements),new_rollouts=0)))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_review_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
