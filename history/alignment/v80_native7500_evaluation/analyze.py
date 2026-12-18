"""All420 actual results only; matched contrasts use newnone, never old reference."""
import csv,json
from .common import BASE,ASSETS,ARMS,load_plan,write,sha,now
from .evaluate import validate_result

def main():
    p=load_plan();rows=[]
    for arm in ARMS:
        model=dict(arm=arm,**p['models'][arm])
        assert model['step']==7500
        for shard in range(7):
            state=json.loads((BASE/'evaluation'/arm/f'shard{shard}/status.json').read_text())
            assert state['status']=='completed' and state['completed_trials']==20
            assert state['plan_sha256']==p['identity_sha256'] and state['checkpoint_sha256']==model['sha256']
        for case in p['cases']:
            dest=ASSETS/'rollouts'/arm/case['suite']/case['case_id'];m=json.loads((dest/'metadata.json').read_text())
            assert m['v80_completed'];validate_result(dest,m,case,model,p)
            actual=json.loads((dest/'canonical_start_guard.json').read_text())['actual']
            assert actual==json.loads(__import__('pathlib').Path(case['canonical_start_reference']).read_text())
            rows.append(dict(arm=arm,case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
                perturbation=case['spec'].get('name','clean'),init_state_id=case['spec']['init_state_id'],
                success=int(m['success']),steps=m['steps'],checkpoint_sha256=model['sha256'],
                metadata=str(dest/'metadata.json'),video=str(dest/'simulator_rollout.mp4'),
                source='newnativeanchor7500 exposedLong10development; one seed; no OODtraining'))
    assert len(rows)==420 and len({(r['arm'],r['case_id']) for r in rows})==420
    reference={r['case_id']:r for r in rows if r['arm']=='none'};rates=[]
    for arm in ARMS:
        for category in ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']:
            selected=[r for r in rows if r['arm']==arm and (r['category']!='Clean' if category=='OOD' else r['category']==category)]
            n=len(selected);assert n=={'Clean':20,'OOD':120}.get(category,40)
            wins=[r['case_id'] for r in selected if r['success'] and not reference[r['case_id']]['success']]
            losses=[r['case_id'] for r in selected if not r['success'] and reference[r['case_id']]['success']]
            rates.append(dict(arm=arm,category=category,successes=sum(r['success'] for r in selected),trials=n,
                rate=sum(r['success'] for r in selected)/n,wins_vs_none=wins,losses_vs_none=losses))
    out=ASSETS/'results';out.mkdir(parents=True,exist_ok=True)
    with (out/'rollouts.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'summary.json',dict(status='completed',utc=now(),new_valid_rollouts=420,rates=rates,
        models=p['models'],evaluation_plan_sha256=p['identity_sha256'],case_manifest_sha256=p['case_manifest_sha256'],
        scope=p['roles'],matched_control='newnativeanchor_none7500, sameGPU/commonC0/data/optimizer/budget; oldH100 onlyhistorical',
        new_training_updates=0,no_unseen_final_claim=True))
    if not (BASE/'results').exists():(BASE/'results').symlink_to(out,target_is_directory=True)
    write(BASE/'evaluation_completed.json',dict(status='completed',utc=now(),new_valid_rollouts=420,
        summary=str(out/'summary.json'),summary_sha256=sha(out/'summary.json'),new_training_updates=0))
    lines=['# 原生接口固定V-JEPA2读出：单seed开发对照','','全部420条完成，真实step-limit失败保留；未重复v3 final。','','| 分支 | 条件 | 成功 | 比新none新增成功/失败 |','|---|---|---|---|']
    for r in rates:lines.append(f"| {r['arm']} | {r['category']} | {r['successes']}/{r['trials']} ({100*r['rate']:.1f}%) | {len(r['wins_vs_none'])}/{len(r['losses_vs_none'])} |")
    lines+=['','一个seed、已暴露LIBERO10/Long三视觉类别开发子集，不是完整Plus或未见final。不能把损失、单seed开发胜数或初始接口恢复直接当作普遍鲁棒性提升。','',
        '所有分支共用C0、native784/8reader/原actorLoRA、数据和预算；current/future只改变本轮T1标签，固定语义readout的共同预拟合用过clean当前+近未来标签。C0发布前见过libero_all，后训练仅clean LIBERO10。',
        '','全部正负配对及录像见[逐案例](results/rollouts.csv)。']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print('All420 native-anchor development rollouts validated and paired',flush=True)
if __name__=='__main__':main()
