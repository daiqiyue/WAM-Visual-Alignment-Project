"""Post-hoc fixed all-task review of existing rollouts; no new policy execution."""
from pathlib import Path
import csv
import json
import os
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent
OUTPUT = SHARED / 'assets/cosmos_visual_alignment/v38_theia_full_head/diagnostics/background_review_v2'


def verify_all_new40_completed(plan):
    import subprocess
    from v38.evaluate import load_plan, validate_result
    identity=load_plan()
    assert identity['identity_sha256']==plan['evaluation_plan_sha256']
    jobs=json.loads((ROOT/'alignment/v38/evaluation_jobs.json').read_text())
    assert len(jobs)==4
    ids=set(map(str,jobs.values()))
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids and all(v==['COMPLETED','0:0'] for v in states.values())
    model=dict(arm='full_head_theia',**identity['models']['full_head_theia'])
    cases={c['case_id']:c for c in identity['cases']};seen=set()
    for shard in range(4):
        path=ROOT/f'alignment/v38/evaluation/full_head_theia/shard{shard}/status.json'
        status=json.loads(path.read_text())
        assert status['status']=='completed' and status['completed_trials']==10
        assert status['plan_sha256']==identity['identity_sha256']
        for record in status['results']:
            key=record['case_id'];assert key not in seen;seen.add(key)
            p=Path(record['metadata']);result=json.loads(p.read_text())
            validate_result(p.parent,result,cases[key],model,identity)
    assert seen==set(cases)
    baseline=json.loads((ROOT/'alignment/v37/evaluation_completion.json').read_text())
    assert baseline['status']=='completed' and sha(baseline['summary'])==baseline['summary_sha256']


def main():
    plan = json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    for name,expected in plan['sources'].items():
        assert sha(ROOT/name)==expected, name
    verify_all_new40_completed(plan)
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    (BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    report=[]
    for pair in plan['pairs']:
        videos=[]; metadata={}; actions={}
        for arm in ['raw_control','raw_Theia']:
            source=pair[arm]; folder=Path(source['metadata']).parent
            for field in ['metadata','video','actions']:
                source[field+'_sha256']=sha(source[field])
            m=json.loads(Path(source['metadata']).read_text());metadata[arm]=m
            assert m['status']=='completed' and not m['exceptions']
            assert m['checkpoint_sha256']==source['checkpoint_sha256']
            assert m['case_id']==pair['case_id']
            a=np.load(source['actions']); assert a.shape==(m['steps'],7) and np.isfinite(a).all()
            actions[arm]=a
            indices=[min(i,m['steps']-1) for i in plan['frame_indices']]
            reader=imageio.get_reader(source['video']); frames={}; count=0
            try:
                for i,frame in enumerate(reader):
                    if i in indices:frames[i]=frame
                    count+=1
            finally:reader.close()
            assert count==m['steps'] and set(indices)<=set(frames), (count,m['steps'])
            videos.append((arm,m,indices,frames))
        states=[np.load(Path(pair[a]['metadata']).parent/'initial_sim_state.npy') for a in ['raw_control','raw_Theia']]
        assert np.array_equal(*states)
        width,height=512,256
        sheet=Image.new('RGB',(5*width,2*(height+34)+50),'white');draw=ImageDraw.Draw(sheet)
        for row,(arm,m,indices,frames) in enumerate(videos):
            for col,index in enumerate(indices):
                image=Image.fromarray(frames[index]);assert image.size==(width,height)
                x,y=col*width,row*(height+34)+50
                sheet.paste(image,(x,y+34))
                label=f'{arm} | step {index} | '+('SUCCESS' if m['success'] else 'STEP LIMIT')
                if index != plan['frame_indices'][col]:label+=' (last saved frame)'
                draw.text((x+5,y+8),label,fill='black')
        draw.text((5,5),f"Task {pair['task_index']}: {metadata['raw_Theia']['base_task_name']}",fill='black')
        draw.text((5,24),'External camera (left), wrist (right). Same start; trajectories diverge after execution.',fill='black')
        target=OUTPUT/f"task{pair['task_index']:02d}.png";sheet.save(target)
        first=actions['raw_Theia'][:8]-actions['raw_control'][:8]
        row=dict(task_index=pair['task_index'],case_id=pair['case_id'],base_task_name=metadata['raw_Theia']['base_task_name'],
            paired_initial_state_exact=True,first_chunk_absolute_action_difference_per_component=np.abs(first).mean(axis=0).tolist(),
            first_chunk_gripper_disagreement_steps=int(np.count_nonzero(first[:,6])),contact_sheet=str(target),
            models={a:dict(success=bool(metadata[a]['success']),steps=metadata[a]['steps'],termination_reason=metadata[a]['termination_reason'],
                gripper_switches=int(np.count_nonzero(np.diff(actions[a][:,6]))),
                mean_absolute_action_first6_per_component=np.abs(actions[a][:,:6]).mean(axis=0).tolist(),
                source=pair[a]) for a in ['raw_control','raw_Theia']})
        report.append(row)
    write(OUTPUT/'measurements.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],pairs=report,new_rollouts=0,new_training_updates=0,
        scope='Post-hoc all10background tasks, old exposed development cases, not independent or unseen new trials',
        interpretation='First action chunk has same initial observation and noise rules; later states diverge. Action distance and gripper switching do not prove a cause or method benefit.'))
    rows=[]
    for r in report:
        for arm,m in r['models'].items():
            rows.append(dict(task_index=r['task_index'],case_id=r['case_id'],arm=arm,success=int(m['success']),steps=m['steps'],termination_reason=m['termination_reason'],gripper_switches=m['gripper_switches'],base_task_name=r['base_task_name'],video=m['source']['video'],contact_sheet=r['contact_sheet']))
    with (OUTPUT/'cases.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],source_plan_sha256=plan['identity_sha256'],measurements=str(OUTPUT/'measurements.json'),measurements_sha256=sha(OUTPUT/'measurements.json'),new_rollouts=0,new_training_updates=0,visual_review='pending actual image inspection'))


if __name__=='__main__':main()
