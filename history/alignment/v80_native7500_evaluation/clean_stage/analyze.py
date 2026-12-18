"""Extract all60 fixed clean outcomes after actual terminal GPU completion.

This uses the already locked primary metrics; it neither selects weights nor
redefines the full420 development evaluation as completed.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

from v80_native7500_evaluation.progress_audit.snapshot import validate

BASE=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
ASSETS=Path('/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation')
ARMS=('none','current','future')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    plan=read(BASE/'evaluation_plan.json')
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    protocol=read(HERE/'protocol.json');assert protocol['identity_sha256']==digest({k:v for k,v in protocol.items() if k!='identity_sha256'})
    assert protocol['evaluation_plan_sha256']==plan['identity_sha256']
    assert sha(__file__)==protocol['analysis_sha256'] and sha(BASE/'progress_audit/snapshot.py')==protocol['validation_helper_sha256']
    assert sha(BASE/'evaluate.py')==plan['sources']['alignment/v80_native7500_evaluation/evaluate.py']
    cases=[c for c in plan['cases'] if c['suite']=='clean'];assert len(cases)==20 and cases==plan['cases'][:20]
    assert sorted((c['task_index'],c['spec']['init_state_id']) for c in cases)==[(t,i) for t in range(10) for i in (7,8)]
    jobs=read(BASE/'jobs.json');rows=[];accounting={}
    for arm in ARMS:
        assert plan['models'][arm]['step']==7500
        deployment=read(BASE/f'deployment_verified_{arm}.json')
        assert deployment['status']=='completed' and deployment['checkpoint_sha256']==plan['models'][arm]['sha256']
        job=str(jobs['clean-'+arm]['job'])
        raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
        q=next(x.split('|') for x in raw.splitlines() if x.split('|')[0]==job)
        assert q[1:3]==['COMPLETED','0:0'],f'Infrastructure is not a successful terminal clean job: {q}'
        status=read(BASE/'evaluation'/arm/'shard0/status.json')
        assert status['status']=='completed' and status['completed_trials']==20 and status['plan_sha256']==plan['identity_sha256']
        assert status['checkpoint_sha256']==plan['models'][arm]['sha256']
        assert {r['case_id'] for r in status['results']}=={c['case_id'] for c in cases}
        accounting[arm]=dict(GPU_job=int(job),GPU_seconds=int(q[3]),state='COMPLETED0:0')
        for c in cases:
            dest=ASSETS/'rollouts'/arm/'clean'/c['case_id'];m=read(dest/'metadata.json')
            row=validate(dest,m,c,arm,plan);assert str(row['job_id'])==job
            rows.append(row)
    cells={(r['arm'],r['case_id']):r for r in rows};assert len(cells)==60
    rates=[dict(arm=a,successes=sum(r['success'] for r in rows if r['arm']==a),trials=20) for a in ARMS]
    pairs=[]
    for treatment,control in [('current','none'),('future','none'),('future','current')]:
        wins=[];losses=[]
        for c in cases:
            x,y=cells[treatment,c['case_id']],cells[control,c['case_id']]
            if x['success']>y['success']:wins.append(c['case_id'])
            if x['success']<y['success']:losses.append(c['case_id'])
        pairs.append(dict(treatment=treatment,control=control,wins=wins,losses=losses,
            net_success_difference=len(wins)-len(losses),trials=20))
    old=read(BASE.parents[0]/'v69_native_regression/completion.json')
    assert old['status']=='completed' and old['trials']==20
    refs=[dict(label='Old20k learned32, historical different system',successes=old['original_learned32_successes'],trials=20,checkpoint_sha256=old['source_checkpoint_sha256']),
          dict(label='Same old20k weights, restorednative784, zero-update reference',successes=old['native_restored_successes'],trials=20,checkpoint_sha256=old['source_checkpoint_sha256'])]
    from v34 import safe_storage
    safe_storage.BASE=HERE;capacity=safe_storage.storage_check(5_000_000)
    now=datetime.datetime.now(datetime.timezone.utc);out=ASSETS/'clean_stage'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    result=dict(status='completed_clean_stage_only',utc=now.isoformat(),rates=rates,pairs=pairs,
        new_valid_clean_rollouts=60,checkpoint_step=7500,models=plan['models'],
        evaluation_plan_sha256=plan['identity_sha256'],source_protocol_sha256=protocol['identity_sha256'],
        accounting=accounting,old_historical_references=refs,old_reference_source_sha256=sha(BASE.parents[0]/'v69_native_regression/completion.json'),
        capacity=capacity,new_training_updates=0,new_rollouts_run=0,
        scope='One seed,20exposed clean cases (ten tasks×twoinitializations); not OOD benefit or full420 completion. Historical20k reference is not a same-budget alignment control.',
        OOD_success_rate=None,full420_assessed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'clean_rollouts.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=['# 固定7500模型的完整clean阶段结果','','60条新clean全部完成并独立验证；未运行新训练。','','| 分支 | 成功数 | clean成功率 |','|---|---:|---:|']
    for z in rates:text.append(f"| {z['arm']} | {z['successes']}/20 | {100*z['successes']/20:.1f}% |")
    text+=['','| 配对比较 | 新增成功案例 | 新增失败案例 |','|---|---|---|']
    for z in pairs:text.append(f"| {z['treatment']} vs {z['control']} | {', '.join(z['wins']) or '无'} | {', '.join(z['losses']) or '无'} |")
    text+=['','原失败32接口的旧20k模型为5/20；同一旧权重恢复native784为20/20（零更新）。这两个历史参考与本轮7500权重不同；只有本轮none/current/future是同预算对齐对照。',
        '','本轮仍是原动作主体冻结、LoRA适配，没有从头完整训练新action head；未把接口修复归功于alignment。',
        '','20例，一个训练seed，案例已暴露；不据clean结果更换checkpoint或删减OOD案例。所有360固定OOD保持原计划；本报告不汇总OOD成绩。',
        '','完整逐案例、录像路径与全部正负配对均保留。起点及随机数规则配对，执行后状态自然分歧。']
    (out/'findings.md').write_text('\n'.join(text)+'\n')
    pointer=dict(status='completed_clean_stage_only',summary=str(out/'summary.json'),summary_sha256=sha(out/'summary.json'),report=str(out/'findings.md'),rates=rates,new_valid_clean_rollouts=60,full420_assessed=False)
    (HERE/'completed.json').write_text(json.dumps(pointer,indent=2)+'\n')
    if not (HERE/'results').exists():(HERE/'results').symlink_to(out,target_is_directory=True)
    print(json.dumps(pointer,indent=2),flush=True)

if __name__=='__main__':main()
