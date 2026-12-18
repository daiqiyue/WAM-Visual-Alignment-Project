import csv,json
from pathlib import Path
from .evaluate import BASE,ASSETS,load_plan,validate_result
from v33.common import ROOT,write,sha,now


def main():
    p=load_plan();model=dict(arm='csa_attention',**p['models']['csa_attention'])
    oldroot=ROOT/'alignment/v56/results';old=list(csv.DictReader((oldroot/'rollouts.csv').open()))
    matched={r['case_id']:r for r in old if r['arm']=='uniform_attention'};assert len(matched)==140
    for shard in range(7):
        s=json.loads((BASE/'evaluation/csa_attention'/f'shard{shard}'/'status.json').read_text())
        assert s['status']=='completed' and s['completed_trials']==20
    rows=[];gains={};losses={}
    for case in p['cases']:
        cid=case['case_id'];dest=ASSETS/'rollouts/csa_attention'/case['suite']/cid
        m=json.loads((dest/'metadata.json').read_text());assert m['v71_completed'];validate_result(dest,m,case,model,p)
        previous=Path(matched[cid]['metadata']).parent
        actual=json.loads((dest/'canonical_start_guard.json').read_text())['actual']
        assert actual==json.loads((previous/'canonical_start_guard.json').read_text())['actual']
        before=bool(int(matched[cid]['success']));success=bool(m['success']);category=case['category']
        if success and not before:gains.setdefault(category,[]).append(cid)
        if before and not success:losses.setdefault(category,[]).append(cid)
        rows.append(dict(arm='csa_attention',case_id=cid,task_index=case['task_index'],category=category,success=int(success),uniform_success=int(before),
            pair='gain' if success and not before else 'loss' if before and not success else 'both_success' if success else 'both_failure',
            steps=m['steps'],checkpoint_sha256=model['sha256'],metadata=str(dest/'metadata.json'),video=str(dest/'simulator_rollout.mp4'),source='newv71 alreadytrainedCSA20k exposedLong10development; no retraining'))
    rates=[]
    for cat in ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']:
        chosen=[r for r in rows if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        rates.append(dict(category=cat,csa_successes=sum(r['success'] for r in chosen),uniform_successes=sum(r['uniform_success'] for r in chosen),trials=len(chosen),
            wins=[r['case_id'] for r in chosen if r['pair']=='gain'],losses=[r['case_id'] for r in chosen if r['pair']=='loss']))
    results=ASSETS/'results';results.mkdir(parents=True,exist_ok=True)
    with (results/'rollouts.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(results/'summary.json',dict(status='completed',utc=now(),new_valid_rollouts=140,checkpoint_sha256=model['sha256'],rates=rates,training_updates_added=0,scope=p['roles'],no_unseen_final_claim=True,matched_control='uniform_attention20k'))
    link=BASE/'results'
    if not link.exists():link.symlink_to(results,target_is_directory=True)
    write(BASE/'evaluation_completion.json',dict(status='completed',utc=now(),new_valid_rollouts=140,new_training_updates=0,summary=str(results/'summary.json'),summary_sha256=sha(results/'summary.json')))
    text=['# 已训练CSA空间注意力对齐：开发评测完成','','140条固定开发rollout，未重新训练或改变20k端点。仅clean LIBERO10后训练，无增强；C0发布前见过libero_all。','','| 条件 | CSA | 匹配uniform | 新增成功/失败 |','|---|---|---|---|']
    for r in rates:
        n=r['trials'];text.append(f"| {r['category']} | {r['csa_successes']}/{n} ({100*r['csa_successes']/n:.1f}%) | {r['uniform_successes']}/{n} ({100*r['uniform_successes']/n:.1f}%) | {len(r['wins'])}/{len(r['losses'])} |")
    text += ['','主要对照是同架构/初始化/数据/20k预算/冻结范围/学习率/点监督与原视频动作目标的uniform-attention。CSA额外使用冻结CLIP+CSA核心的当前RGB/任务文本空间目标，训练教师成本不同；推理不保留教师或loss projector。不是完整SCLIP复现。',
        '','一个seed、已暴露的LIBERO10/Long三视觉类开发子集，不是完整LIBERO-Plus或未见final。全部配对成功/失败与录像见[逐条结果](results/rollouts.csv)。不依据本结果换checkpoint或筛选案例。',
        '','LIBERO-Plus OOD接近clean的总目标仍未被这些单seed子集成绩单独证明。']
    (BASE/'findings.md').write_text('\n'.join(text)+'\n');print(json.dumps(rates),flush=True)


if __name__=='__main__':main()
