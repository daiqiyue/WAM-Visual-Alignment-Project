"""Independent CPU verification of real integration observations."""
import json
import numpy as np
from v33.common import ROOT,write,sha,digest,now
BASE=ROOT/'alignment/v83_policy_head_integration'

def main():
    p=json.loads((BASE/'plan.json').read_text());receipt=json.loads((BASE/'GPU_completed.json').read_text())
    result=__import__('pathlib').Path(receipt['results']);assert sha(result/'completed.json')==receipt['source_sha256']
    d=json.loads((result/'completed.json').read_text());assert d['plan_sha256']==p['identity_sha256']
    assert d['optimizer_updates']==d['new_rollouts']==0
    observed={(r['interface'],r['head_initialization']) for r in d['conditions']}
    assert observed=={(i,j) for i in p['interfaces'] for j in p['initializations']}
    exact=0
    for row in d['conditions']:
        assert row['contract']['head']['trainable_parameters']==163548680
        assert row['optimizer_updates']==row['new_rollouts']==0
        assert row['whole_policy_restore_actions_exact'] and not row['nonzero_optimizer_resume_tested']
        assert row['no_GT_future_in_action_condition'] and row['unchanged_after_backward_and_final_restore']
        assert set(row['strict_checkpoint_rejections'])=={'interface','optimizer_order','dtype'}
        assert row['policy_trainables_restored_after_test_corruption']==['head','video','reader']
        assert row['zero_step_whole_policy_serialized_bytes']>650000000
        for g in row['gradients'].values():assert g['all_finite'] and g['gradient_L2']>0 and g['nonzero_gradient_tensors']>0
        assert len(row['validation_rows'])==len(p['validation_indices'])
        for v in row['validation_rows']:
            a=np.asarray(v['physical_actions']);b=np.asarray(v['pre_upgrade_actions'])
            assert a.shape==b.shape==(8,7) and np.isfinite(a).all()
            if row['head_initialization']=='reference':
                assert np.array_equal(a,b) and v['exact_reference_actions'] and v['max_abs_reference_difference']==0
                exact+=1
        assert row['contract']['teacher_in_policy_input'] is False
    for interface in p['interfaces']:
        a,b=[r for r in d['conditions'] if r['interface']==interface]
        assert a['pre_upgrade_video_trainables_sha256']==b['pre_upgrade_video_trainables_sha256']
    proof=dict(status='completed_GPU_CPU_verified',utc=now(),GPU_job=d['GPU_job'],
               source_sha256=receipt['source_sha256'],plan_sha256=p['identity_sha256'],
               conditions=len(d['conditions']),reference_policy_exact_action_checks=exact,
               actual_end_to_end_gradient_checks=len(d['conditions']),whole_policy_zero_step_restore_checks=len(d['conditions']),
               initialized_AdamW_state_empty=True,nonzero_optimizer_resume_tested=False,
               optimizer_updates=0,new_rollouts=0,new_trained_policy_created=False)
    write(result/'CPU_verified.json',proof)
    text='''# 完整动作头已接入两种真实策略：零更新检查完成

已核验learned32与native784_residual8两种接口，每种分别构建发布参考权重完整微调、原生同结构随机初始化完整训练范围，共4个条件。只检查初始化、forward、backward、保存恢复；没有训练更新或新rollout。

- 参考权重完整头与升级前策略的8个固定验证输出逐元素完全一致；随机完整头完成finite实际策略前向，不能称已有控制能力。
- 每个条件实际action loss反传至完整163,548,680参数动作头、对应reader/状态预测器与视频LoRA；原视频loss也能反传至视频LoRA。
- 所有AdamW可更新参数按名称核验；完整可训练策略在内存序列化，故意临时改动head/video/reader后恢复，参数、RNG及动作精确恢复。这里只验证step0空优化器状态，不证明非零momentum或训练恢复。
- 错误接口/初始化、优化器参数顺序、参数dtype均在复制前被拒绝，避免静默加载历史不兼容权重。
- 保留原视频future-noise位置、时间精度、动作归一化和采样实现，不引入新教师或训练增强。所有新梯度仅用固定clean训练窗口；验证episode独立。

这补齐的是可用实现与训练前契约，不是训练充分性、clean/OOD控制收益。全头小样本拟合、非零优化器恢复与新训练仍未运行；不继续增加旧失败分支步数。

'''
    text+='原始测量：'+str(result/'completed.json')+'\n'
    (result/'findings.md').write_text(text)
    write(BASE/'completed.json',dict(**proof,results=str(result),report=str(result/'findings.md'),report_sha256=sha(result/'findings.md')))
    print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
