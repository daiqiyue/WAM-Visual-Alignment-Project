"""CPU-only fixed-step contact sheets of already exposed v7 development videos."""
import csv
import hashlib
import json
from pathlib import Path
import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
OLD=ROOT/'alignment/v7'
MODES=['warm_baseline','warm_dinov2','warm_theia']
LABELS=['No alignment','DINOv2','Theia']
STEPS=[0,100,200,300,400,500]

def csv_rows(path):return list(csv.DictReader(Path(path).open()))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    config=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    dest=Path(config['assets_root'])/'generated_data/alignment/v8/video_review'
    dest.mkdir(parents=True,exist_ok=True)
    alias=BASE/'video_review'
    if alias.is_symlink():assert alias.resolve()==dest.resolve()
    else:assert not alias.exists();alias.symlink_to(dest,target_is_directory=True)
    rows=csv_rows(OLD/'closedloop_by_case.csv');lookup={(r['mode'],r['case_id']):r for r in rows}
    pairs=csv_rows(OLD/'closedloop_paired_cases.csv')
    chosen=set(r['case_id'] for r in pairs if r['comparison'] in ['gain','loss'])
    rules={case:'all cases whose success label changes versus matched control' for case in chosen}
    background=sorted([r for r in rows if r['mode']=='warm_baseline' and r['category']=='Background Textures'],key=lambda r:int(r['task_index']))
    for success in ['True','False']:
        candidate=next(r for r in background if all(lookup[(mode,r['case_id'])]['success']==success for mode in MODES))
        chosen.add(candidate['case_id']);rules[candidate['case_id']]=f'lowest task index background case with all3 success={success}'
    assert len(chosen)==4
    plan=dict(status='selected_from_already_exposed_development',cases=sorted(chosen),rules=rules,steps=STEPS,
        sources={str(p.relative_to(ROOT)):sha(p) for p in [OLD/'closedloop_by_case.csv',OLD/'closedloop_paired_cases.csv']},
        scope='qualitative diagnostic selection, not a new score or unseen test',new_rollouts=0,new_GPU_computation=False,
        notes=['Same initial state/RNG rule, later trajectories may diverge.',
               'Recorded observations precede their associated action; simulator outcome is authoritative.',
               'Cells after termination are blank, never repeated frames.','No human review is claimed.'])
    plan['identity_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    lock=BASE/'evidence/previous_video_review_plan.json'
    if lock.exists():assert json.loads(lock.read_text())==plan
    else:lock.write_text(json.dumps(plan,indent=2)+'\n')
    records=[]
    plt.rcParams.update({'font.size':9})
    for case in sorted(chosen):
        fig,axs=plt.subplots(3,len(STEPS),figsize=(19,7))
        exemplar=lookup[(MODES[0],case)]
        for row_index,(mode,label) in enumerate(zip(MODES,LABELS)):
            row=lookup[(mode,case)];video=Path(row['video']);captures={}
            with av.open(str(video)) as container:
                for i,frame in enumerate(container.decode(video=0)):
                    if i in STEPS:captures[i]=frame.to_ndarray(format='rgb24')
            assert 0 in captures
            records.append(dict(case_id=case,mode=mode,video=str(video),video_sha256=sha(video),
                simulator_success=row['success']=='True',total_steps=int(row['steps']),captured_steps=sorted(captures),
                rule=rules[case],human_review=False))
            for col,step in enumerate(STEPS):
                ax=axs[row_index,col];ax.axis('off')
                if step in captures:ax.imshow(captures[step])
                else:ax.text(.5,.5,f'Ended at {row["steps"]} steps',ha='center',va='center',transform=ax.transAxes)
                if row_index==0:ax.set_title(f'Before action {step}')
                if col==0:ax.text(-.03,.5,f'{label}\nSuccess={row["success"]}',ha='right',va='center',transform=ax.transAxes)
        fig.suptitle(f'{case} | task {exemplar["task_index"]} | {exemplar["category"]}\nExposed v7 development, seed0; actual observations; later states differ',fontsize=12)
        fig.tight_layout();fig.savefig(dest/f'{case}.png',dpi=150,bbox_inches='tight');plt.close(fig)
    result=dict(status='completed',cases=4,videos=12,records=records,plan_sha256=plan['identity_sha256'],
                new_rollouts=0,new_GPU_computation=False,human_reviews=0)
    (BASE/'evidence/previous_video_contacts.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='completed',case_ids=sorted(chosen),output=str(dest))))

if __name__=='__main__':main()
