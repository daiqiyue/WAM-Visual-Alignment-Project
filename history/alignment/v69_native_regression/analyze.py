import csv,json,subprocess
from pathlib import Path
from .common import BASE,ASSETS,ROOT,plan,now,sha,write
from v67_arps.evaluate import validate_result


def main():
    p=plan();rows=[];statuses=[]
    for shard in range(4):
        q=BASE/'evaluation/native_restore'/f'shard{shard}'/'status.json'
        d=json.loads(q.read_text());statuses.append(d)
        assert d['status']=='completed' and d['completed_trials']==5 and d['native_weights_unchanged'],(shard,d)
    old=list(csv.DictReader((ROOT/'alignment/v67_arps/results/rollouts.csv').open()))
    old={r['case_id']:r for r in old if r['arm']=='none' and r['category']=='Clean'}
    for case in p['cases']:
        cid=case['case_id'];dest=ASSETS/'rollouts/native_restore/clean'/cid
        meta=json.loads((dest/'metadata.json').read_text());assert meta['v69_completed']
        validate_result(dest,meta,case,p['model'],p)
        original=Path(old[cid]['metadata']).parent
        guard=json.loads((dest/'canonical_start_guard.json').read_text())
        assert guard['actual']==json.loads((original/'canonical_start_guard.json').read_text())['actual']
        assert meta['checkpoint_sha256']==old[cid]['checkpoint_sha256']==p['model']['sha256']
        success=bool(meta['success']);before=bool(int(old[cid]['success']))
        rows.append(dict(case_id=cid,task_index=case['task_index'],native_restored_success=int(success),original_learned32_success=int(before),
            pair='gain' if success and not before else 'loss' if before and not success else 'both_success' if success else 'both_failure',
            steps=meta['steps'],termination_reason=meta['termination_reason'],checkpoint_sha256=meta['checkpoint_sha256'],metadata=str(dest/'metadata.json'),video=str(dest/'simulator_rollout.mp4'),source='new zero-update clean development diagnostic'))
    assert len(rows)==20 and len({r['case_id'] for r in rows})==20
    with (BASE/'paired_clean_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    successes=sum(r['native_restored_success'] for r in rows);before=sum(r['original_learned32_success'] for r in rows)
    wins=[r['case_id'] for r in rows if r['pair']=='gain'];losses=[r['case_id'] for r in rows if r['pair']=='loss']
    result=dict(status='completed',utc=now(),new_valid_rollouts=20,new_training_updates=0,
        source_checkpoint_sha256=p['model']['sha256'],plan_sha256=p['identity_sha256'],
        native_restored_successes=successes,original_learned32_successes=before,trials=20,
        wins=wins,losses=losses,all_initial_states_RGB_proprio_exact=True,all_rng_cache_and_routes_verified=True,
        native_action_weights_unchanged=True,OOD_evaluations=0,role='one seed20 exposed clean diagnostic cases; memory-route intervention, not alignment improvement',
        sources={str(BASE/'evaluation/native_restore'/f'shard{s}'/'status.json'):sha(BASE/'evaluation/native_restore'/f'shard{s}'/'status.json') for s in range(4)})
    write(BASE/'completion.json',result)
    text=f'''# 原生视觉输入恢复的clean闭环回归

实际完成20条新开发rollout；0训练更新，0 OOD评测。固定同一个none20k checkpoint（SHA {p['model']['sha256']}），仅把学习32-token memory改为原生H17全部784token，动作头、视频LoRA、精度、动作归一化、位置和重规划保持。

| 设置 | clean成功 |
|---|---|
| 原学习32-token（已有结果） | {before}/20 ({100*before/20:.1f}%) |
| 恢复原生784-token（本轮新回归） | {successes}/20 ({100*successes/20:.1f}%) |
| 旧warm dense训练基线（已有参考，权重不同） | 20/20 (100.0%) |

相对原学习32：{len(wins)}例由失败变成功，{len(losses)}例由成功变失败。全部20起点的物理状态/RGB/proprio与原记录精确配对，每trial重置缓存/counter/RNG；执行后轨迹自然分歧。真实520步失败保留，不为改善成绩重跑。逐条结果和全部录像： [配对表](paired_clean_results.csv)。

此实验只证明该checkpoint在原生memory接口下的clean控制表现，不是新的视觉对齐收益，不支持LIBERO-Plus鲁棒性结论。不能将旧warm参考与本轮输入干预混为同一权重对照。原v67及v3/v4结果、checkpoint与协议未覆盖。

下一步：根据clean恢复程度决定native-interface-preserving视觉对齐的准入；不向失败的32-token模型继续加步数。LIBERO-Plus接近clean的总目标尚未达到。
'''
    (BASE/'findings.md').write_text(text)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
