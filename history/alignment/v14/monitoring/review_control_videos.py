"""Use all gains/losses and deterministic reference cases from completed videos."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'alignment/v14';HERE=BASE/'evaluation_overlap'
PLAN=BASE/'monitoring/video_review_plan.json'
MODES=['native_background_aug','native_background_readout']


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def csv_rows(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def prepare():
    assert not PLAN.exists()
    result=read(HERE/'background_pair_completed.json');assert result['valid_trials']==80
    pairs=csv_rows(HERE/'background_pair_paired_cases.csv');rows=csv_rows(HERE/'background_pair_by_case.csv')
    protocol=read(HERE/'protocol.json');cases={c['case_id']:c for c in protocol['cases']};reasons={}
    def add(case,why):reasons.setdefault(case,[]).append(why)
    overall=next(r for r in result['paired_differences'] if r['group']=='OOD')
    for case in overall['gains']:add(case,'all OOD gains')
    for case in overall['losses']:add(case,'all OOD losses')
    for category in ['Clean','Light Conditions','Background Textures','Sensor Noise']:
        common=[r['case_id'] for r in pairs if cases[r['case_id']]['category']==category
                and r['control_success'].lower()=='false' and r['method_success'].lower()=='false']
        if common:add(sorted(common)[0],'lowest-ID common failure: '+category)
    success=[r['case_id'] for r in pairs if cases[r['case_id']]['suite']=='plus'
             and r['control_success'].lower()=='true' and r['method_success'].lower()=='true']
    if success:add(sorted(success)[0],'lowest-ID common OOD success')
    selected=[]
    for case_id in sorted(reasons):
        videos=[]
        for mode in MODES:
            row=next(r for r in rows if r['model']==mode and r['case_id']==case_id)
            videos.append(dict(model=mode,success=row['success'].lower()=='true',steps=int(row['steps']),
                               video=row['video'],video_sha256=sha(row['video']),metadata=row['metadata'],metadata_sha256=sha(row['metadata'])))
        selected.append(dict(case=cases[case_id],reasons=reasons[case_id],videos=videos))
    value=dict(status='fixed_after_complete_outcome_table_before_video_inspection',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               input_result_sha256=sha(HERE/'background_pair_completed.json'),protocol_sha256=protocol['identity_sha256'],
               selection_rule='All gains and losses, then lowest-ID common failure per category and lowest-ID common OOD success; no video-content selection',
               selected=selected,frame_fractions=[0,1/3,2/3,1],source_sha256=sha(__file__),
               batch_source_sha256=sha(Path(__file__).with_suffix('.sbatch')),new_policy_rollouts=0,human_review_count=0,
               frame_pairing='Each row uses fractions of its own recorded rollout, not matching physical states or absolute times after the start')
    value['identity_sha256']=digest(value);PLAN.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(plan=str(PLAN),case_count=len(selected),case_ids=[r['case']['case_id'] for r in selected],identity_sha256=value['identity_sha256']),indent=2))


def render():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read(PLAN);assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert sha(__file__)==plan['source_sha256'] and sha(Path(__file__).with_suffix('.sbatch'))==plan['batch_source_sha256']
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assets=Path(read(ROOT/'alignment/v6/storage.json')['assets_root']);output=assets/'figures/v14_control_video_review/fixed_attempt0';output.mkdir(parents=True,exist_ok=False)
    records=[];lines=['# 固定录像案例索引','',plan['selection_rule'],'',
                      '这是实际闭环录像的CPU抽帧。每行按自身录像长度的比例取帧，后续帧不是同一物理状态或同一绝对时间。没有新增rollout，也没有人类审阅或自动语义失败标签。','',
                      '| 案例 | 扰动类别 | 基线 | 对齐 | 抽帧图 | 两份原录像 |','|---|---|---|---|---|---|']
    for entry in plan['selected']:
        case=entry['case'];fig,axes=plt.subplots(2,4,figsize=(16,6.2));decoded=[]
        for i,video in enumerate(entry['videos']):
            assert sha(video['video'])==video['video_sha256'] and sha(video['metadata'])==video['metadata_sha256']
            cap=cv2.VideoCapture(video['video']);assert cap.isOpened(),video['video'];count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert count>0
            frame_info=[]
            for j,fraction in enumerate(plan['frame_fractions']):
                requested=round(fraction*(count-1));assert cap.set(cv2.CAP_PROP_POS_FRAMES,requested)
                ok,bgr=cap.read();assert ok and bgr is not None,(video['video'],requested)
                actual=cap.get(cv2.CAP_PROP_POS_FRAMES)-1
                axes[i,j].imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));axes[i,j].axis('off')
                axes[i,j].set_title(f'{100*fraction:.0f}% of this rollout; frame {actual:.0f}/{count-1}',fontsize=9)
                frame_info.append(dict(fraction=fraction,requested_frame=requested,decoder_reported_frame=actual))
            cap.release();label='Background baseline' if i==0 else 'Background + readout alignment';outcome='SUCCESS' if video['success'] else '520-STEP FAILURE'
            axes[i,0].text(-.03,.5,f'{label}\n{outcome}\n{video["steps"]} steps',transform=axes[i,0].transAxes,rotation=90,ha='right',va='center',fontsize=9)
            decoded.append(dict(model=video['model'],video=video['video'],frames=count,selections=frame_info))
        title=case['case_id']+' | '+case['category']+' | '+case['spec']['base_task_name'].replace('_',' ')
        fig.suptitle(title,fontsize=10,wrap=True);fig.text(.5,.015,'Recorded control trajectories; rollout fractions do not imply paired states after the shared start.',ha='center',fontsize=9)
        fig.tight_layout(rect=(.035,.045,1,.93));path=output/(case['case_id']+'.png');fig.savefig(path,dpi=150);plt.close(fig)
        records.append(dict(case_id=case['case_id'],category=case['category'],reasons=entry['reasons'],figure=str(path),decoded=decoded))
        outcomes=['success' if v['success'] else '520-step failure' for v in entry['videos']]
        links=' / '.join(f'[{v["model"]}]({v["video"]})' for v in entry['videos'])
        lines.append(f'| {case["case_id"]} | {case["category"]} | {outcomes[0]} | {outcomes[1]} | [PNG]({path}) | {links} |')
    result=dict(status='completed_fixed_real_video_contact_sheets_CPU',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                plan_sha256=plan['identity_sha256'],selected_case_count=len(records),records=records,new_policy_rollouts=0,human_reviews=0,
                semantic_failure_annotations='unavailable; contact sheets alone do not establish cause',scope=plan['frame_pairing'])
    target=BASE/'monitoring/video_review_completed.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'video_review_index.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(status=result['status'],cases=len(records),index=str(HERE/'video_review_index.md'),figures=str(output)),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    prepare() if args.prepare else render()


if __name__=='__main__':main()
