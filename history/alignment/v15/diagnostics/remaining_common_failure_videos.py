"""CPU contact sheets for the fixed common failures absent from prior v14 review."""
import argparse
import datetime
import json
import os
from pathlib import Path
from v15.prepare_training import ROOT,BASE,PARENT,sha,digest,read

HERE=Path(__file__).parent
PLAN=HERE/'remaining_common_failure_videos_plan.json'


def prepare():
    assert not PLAN.exists()
    overlap=read(HERE/'failure_overlap_completed/summary.json')
    common=next(row for row in overlap['overlap'] if row['group']=='OOD')['all12_failure']
    prior=read(PARENT/'monitoring/video_review_plan.json')
    reviewed={entry['case']['case_id'] for entry in prior['selected']}
    cases=read(BASE/'training_plan.json')['evaluation_cases'];by_id={c['case_id']:c for c in cases}
    selected=[];folder=PARENT/'outputs/native_eval2000_attempt0/native_photometric/seed0'
    for key in sorted(set(common)-reviewed):
        case=by_id[key];clean=next(c for c in cases if c['suite']=='clean' and c['task_index']==case['task_index'])
        videos=[]
        for role,item in [('Clean reference',clean),('OOD common failure',case)]:
            dest=folder/item['suite']/item['case_id'];metadata=read(dest/'metadata.json')
            assert metadata['status']=='completed'
            paths={name:str(dest/name) for name in ['simulator_rollout.mp4','metadata.json','first_input.json','initial_sim_state.npy']}
            videos.append(dict(role=role,case_id=item['case_id'],success=metadata['success'],steps=metadata['steps'],
                paths=paths,sha256={name:sha(path) for name,path in paths.items()}))
        selected.append(dict(case=case,clean_case=clean,videos=videos))
    assert len(selected)==6
    value=dict(status='frozen_remaining_common_failure_selection_before_new_frame_decoding',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_overlap_sha256=sha(HERE/'failure_overlap_completed/summary.json'),
        prior_review_plan_sha256=prior['identity_sha256'],selection='Every all12-model common OOD failure absent from v14 fixed review, plus same-task clean reference; no video-content selection',
        model='completed v14 native_photometric seed0 fixed2000; strongest native-domain baseline selected from already exposed results',
        selected=selected,frame_fractions=[0,.5,1],sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_suffix('.sbatch')]},
        scope='Same policy clean vs OOD; only first state/input can be paired, later rollout fractions diverge',new_policy_rollouts=0,new_GPU_jobs=0,human_reviews=0)
    value['identity_sha256']=digest(value);PLAN.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(plan_sha256=value['identity_sha256'],cases=[entry['case']['case_id'] for entry in selected],new_GPU_jobs=0),indent=2))


def render():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read(PLAN);assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for path,expected in plan['sources'].items():assert sha(ROOT/path)==expected
    out=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v15_remaining_common_failure_videos/fixed_attempt0'
    assert not out.exists();out.mkdir(parents=True)
    import cv2
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=[]
    for entry in plan['selected']:
        first,second=entry['videos'];a=read(first['paths']['first_input.json']);b=read(second['paths']['first_input.json'])
        state_equal=np.array_equal(np.load(first['paths']['initial_sim_state.npy']),np.load(second['paths']['initial_sim_state.npy']))
        inputs={key:a[key]==b[key] for key in a};assert set(a)==set(b)
        fig,axes=plt.subplots(2,3,figsize=(14,6));decoding=[]
        for i,video in enumerate(entry['videos']):
            for name,path in video['paths'].items():assert sha(path)==video['sha256'][name]
            cap=cv2.VideoCapture(video['paths']['simulator_rollout.mp4']);assert cap.isOpened()
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert count>0;indices=[]
            for j,fraction in enumerate(plan['frame_fractions']):
                index=round(fraction*(count-1));assert cap.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok,pixels=cap.read();assert ok and pixels is not None
                actual=cap.get(cv2.CAP_PROP_POS_FRAMES)-1
                axes[i,j].imshow(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB));axes[i,j].axis('off')
                axes[i,j].set_title(f'{video["role"]}: {100*fraction:.0f}% of its rollout; frame {actual:.0f}/{count-1}',fontsize=9)
                indices.append(dict(fraction=fraction,requested_frame=index,decoder_frame=actual))
            cap.release();outcome='SUCCESS' if video['success'] else '520-STEP FAILURE'
            axes[i,0].text(-.025,.5,f'{video["case_id"]}\n{outcome}',transform=axes[i,0].transAxes,rotation=90,ha='right',va='center',fontsize=9)
            decoding.append(dict(case_id=video['case_id'],video=video['paths']['simulator_rollout.mp4'],frames=count,selections=indices))
        case=entry['case'];fig.suptitle(case['case_id']+' | '+case['category']+' | '+case['spec']['base_task_name'].replace('_',' '),fontsize=10,wrap=True)
        fig.text(.5,.015,'Same recorded policy. Only initial physical state is checked; later fractions are not shared times or shared states.',ha='center',fontsize=9)
        fig.tight_layout(rect=[.025,.04,1,.93]);path=out/(case['case_id']+'.png');fig.savefig(path,dpi=150);plt.close(fig)
        result.append(dict(case_id=case['case_id'],category=case['category'],clean_case=entry['clean_case']['case_id'],
            initial_physics_exact=state_equal,initial_input_equal=inputs,figure=str(path),decoded=decoding))
    certificate=dict(status='completed_CPU_remaining_common_failure_contact_sheets',CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),records=result,
        new_GPU_jobs=0,new_policy_rollouts=0,human_reviews=0,semantic_causal_failure_annotations='unavailable; requires evidence beyond contact sheets')
    target=HERE/'remaining_common_failure_videos_completed.json';assert not target.exists();target.write_text(json.dumps(certificate,indent=2)+'\n')
    print(json.dumps(certificate,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    prepare() if args.prepare else render()
