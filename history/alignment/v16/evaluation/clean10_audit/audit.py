"""Audit every fixed clean case already completed in the ongoing80 development."""
import datetime
import json
import os
from pathlib import Path
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.common import ROOT,BASE,sha,read,selected_plan

HERE=Path(__file__).resolve().parent

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    frozen=read(HERE/'plan.json')
    for path,expected in frozen['sources'].items():assert sha(ROOT/path)==expected,path
    plan=selected_plan();assert plan['identity_sha256']==frozen['training_plan_sha256']
    cases=[c for c in plan['cases'] if c['suite']=='clean']
    assert [c['case_id'] for c in cases]==frozen['case_ids'] and len(cases)==10 and {c['task_index'] for c in cases}==set(range(10))
    rows=[];values={};progress={}
    for model in plan['models']:
        mode=model['mode'];out=BASE/'outputs/native_eval5000_attempt0'/mode/'seed0'
        status=read(out/'status.json');assert status['completed_trials']>=10
        restore=read(out/'checkpoint_restore_exact.json')
        assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==5000
        progress[mode]=dict(status=status['status'],completed_trials=status['completed_trials'],planned_trials=40,job_id=status['job_id'])
        for case in cases:
            row,value=audit_case(plan,model,out,case);row['model']=mode;rows.append(row);values[mode,case['case_id']]=value
    A,B=[m['mode'] for m in plan['models']];pairs=[]
    for case in cases:
        row=paired(values[A,case['case_id']],values[B,case['case_id']],case,A);row['method']=B;pairs.append(row)
    rates=[]
    for mode in [A,B]:
        selected=[r for r in rows if r['model']==mode];successes=sum(r['success'] for r in selected)
        rates.append(dict(model=mode,successes=successes,trials=10,success_rate=successes/10))
    target=HERE/'summary.json';assert not target.exists()
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs)
    result=dict(status='completed20_valid_clean_trials_from_ongoing_development80',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        valid_clean_trials=20,paired_initial_physics_and_input_exact=10,summary=rates,
        gains=[p['case_id'] for p in pairs if p['comparison']=='gain'],losses=[p['case_id'] for p in pairs if p['comparison']=='loss'],
        true520_step_failures=[dict(model=r['model'],case_id=r['case_id']) for r in rows if not r['success']],
        metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},evaluation_progress=progress,
        newly_generated_rollouts=0,new_GPU_jobs=0,complete_OOD_success_rate=None,formal_or_reserved=False,human_reviews=0,
        scope='All10 fixed old clean development cases, seed0/fixed5000; OOD still running; no checkpoint selection or universal robustness claim')
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v16：固定clean10的实际结果（OOD尚在运行）','',result['scope'],'','| 模型 | 成功/案例 | 成功率 |','|---|---:|---:|']
    for r in rates:lines.append(f'| {r["model"]} | {r["successes"]}/10 | {100*r["success_rate"]:.1f}% |')
    lines+=['','全部20条metadata、checkpoint绑定、reset/counter/cache/RNG及真实动作trace审核通过；两模型10个起点/首观察逐case精确配对。',
        f'','对照失败→方法成功：'+str(result['gains'])+'；对照成功→方法失败：'+str(result['losses'])+'。',
        '','真实520步失败原样保留，不为改善成绩重跑；基础设施错误不得充当策略失败。全部10clean均使用，不按成败挑案例；不是v3 final补跑。',
        '','这只是单seed的固定clean开发子集；完整OOD成功率尚不可用。固定5000权重不因本部分结果更换，继续完成既定80条。没有新GPU或rollout。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='metadata_sha256'},indent=2),flush=True)

if __name__=='__main__':main()
