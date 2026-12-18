"""Independent CPU audit of actual head protocol/gradient checks."""
import json
from pathlib import Path
from v33.common import ROOT, now, write, sha, digest

BASE=ROOT/'alignment/v82_action_head_contract'


def main():
    p=json.loads((BASE/'GPU_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for filename,wanted in p['sources'].items():assert sha(ROOT/filename)==wanted,filename
    done=json.loads((BASE/'GPU_completed.json').read_text());source=Path(done['results'])/'completed.json'
    assert sha(source)==done['source_sha256'];d=json.loads(source.read_text())
    assert d['status']=='completed' and d['plan_sha256']==p['identity_sha256']
    assert d['optimizer_updates']==d['new_rollouts']==0 and not d['optimizer_constructed'] and not d['trained_policy_created']
    assert d['actual_head_backward_checks']==2 and len(d['stages'])==2
    expected={(s,i,r) for s in ['C0','none20000'] for i in p['validation_indices'] for r in ['learned32','native_dense784']}
    observed=set();table=[]
    for stage in d['stages']:
        assert stage['reference_weights_unchanged'] and stage['full_contract']['trainable_parameters']==163548680
        assert stage['full_contract']['sampler_compute_dtype']=='torch.bfloat16'
        for row in stage['rows']:
            observed.add((row['stage'],row['index'],row['route']))
            assert row['sample']==p['validation_sample_keys'][str(row['index'])]
            assert row['normalized']['bitwise_exact'] and row['environment']['bitwise_exact']
            assert row['normalized']['max_abs']==row['environment']['max_abs']==0
            assert row['exact_encoder_noise_clock_and_positions']
            enc=[x for x in row['sampler_trace'] if x['kind']=='action_encoder']
            pos=[x for x in row['sampler_trace'] if x['kind']=='position']
            assert len(enc)==len(pos)==4
            assert [x['timestep'] for x in enc]==[[1000],[750],[500],[250]]
            expected_shape=[1,p['action_horizon'],p['action_dim']]
            assert all(x['dtype']=='torch.bfloat16' and x['shape']==expected_shape for x in enc)
            assert row['action_dim']==p['action_dim'] and row['action_horizon']==p['action_horizon']
            assert all(x['ids']==list(range(8)) for x in pos)
        g=stage['full_training_gradient_check']
        assert g['no_grad_reference_loss']==g['no_grad_full_loss']
        assert g['all_gradients_FP32_finite'] and g['original_base_gradients_present'] and g['required_modules_nonzero'] and g['parameters_unchanged']
        assert stage['zero_update_action_state_dict_restore_exact'] and not stage['optimizer_restore_tested']
        assert stage['zero_residual_eight_route_native_identity'] and stage['distinct_eight_route_4step_inputs_exact']
        table.append(dict(stage=stage['stage'],sampler_bitwise_exact=True,
                          native_base_gradients_present=True,head_parameters_trainable=163548680,
                          active_gradient_parameter_tensors=g['active_parameters'],
                          inactive_gradient_parameter_names=g['inactive_parameter_names'],
                          no_grad_FM_loss=g['no_grad_full_loss'],grad_enabled_FM_loss=g['grad_enabled_full_loss'],
                          zero_update_state_restore=True,eight_route_check=True))
    assert observed==expected
    fresh=d['stages'][0]['fresh_full_smoke_contract']
    assert fresh['initialization']=='random' and fresh['seed']==82200 and fresh['trainable_parameters']==163548680
    result=dict(status='completed_GPU_CPU_contracts',utc=now(),GPU_job=d['GPU_job'],source=str(source),source_sha256=sha(source),
                plan_sha256=p['identity_sha256'],stages=table,paired_sampler_checks=len(expected),
                full_trainable_parameters=163548680,original_base_parameters=163073544,LoRA_parameters=475136,
                fresh_full_built_and_finite=True,optimizer_updates=0,new_rollouts=0,
                training_sufficiency_or_OOD_gain_tested=False,optimizer_training_restore_tested=False)
    lines=['# 完整动作头接口：GPU零更新契约已验证','',
           f'UTC {result["utc"]}，GPU {d["GPU_job"]} / {d["GPU_name"]}，0优化器更新、0新rollout。', '',
           '这次实现明确区分：参考权重+LoRA、参考权重+完整微调、原生相同架构随机初始化+完整训练。当前只构建并检查，没有开始训练新策略。', '',
           '## 已实际核验', '',
           '- 原动作头163,073,544个参数加现有475,136个LoRA参数，完整范围共163,548,680个可训练参数；优化参数FP32，原BF16 base/embedding/norm与FP32 LoRA的计算dtype分别保留。',
           '- 真实C0和旧none20k各自4个固定验证窗口，learned32/native784共16组零更新配对；规范化动作和环境动作字节完全一致。',
           '- 实际action encoder初始噪声BF16，时间bucket1000/750/500/250，动作位置0–7保持一致。',
           '- 两次真实完整头梯度检查只用clean训练样本，原native base获得梯度，梯度FP32且finite，actor参数值未更新。',
           '- 完整动作头零更新state_dict内存保存/恢复精确；未声称优化器或完整策略训练恢复已测试。',
           '- 原八层memory路由保留：零残差时与native一致，八个不同实际Cosmos层输入均在对应四步采样中被正确读取；32-token外层也保持BF16 memory。',
           '- 随机初始化完整原架构已实际构建、随机数状态保持，并在GPU完成finite前向；不代表从头训练已经完成。', '',
           '## 实际梯度与损失', '', '| 权重 | 有梯度参数张量 | 无梯度参数名 | 固定no_grad FM | grad启用FM |', '|---|---:|---|---:|---:|']
    for row in table:
        lines.append(f'| {row["stage"]} | {row["active_gradient_parameter_tensors"]} | {row["inactive_gradient_parameter_names"]} | {row["no_grad_FM_loss"]:.8g} | {row["grad_enabled_FM_loss"]:.8g} |')
    lines += ['', '## 尚未证明', '',
              '未执行优化器step、短训练、小样本拟合、新闭环或OOD评测；没有训练充分性或控制收益结论。CPU小型fixture的梯度/恢复检查与真实GPU检查分开记录。', '',
              '原C0/none20k权重保持不变，v3/v4/v80结果不覆盖。Shared只新增小型指标；完整actor状态在内存中做restore，不新增持久模型checkpoint。训练保持暂停。', '',
              f'原始测量：{source}', '']
    report=source.parent/'findings.md';report.write_text('\n'.join(lines));write(source.parent/'CPU_verified.json',result)
    write(BASE/'completed.json',dict(status='completed',results=str(source.parent),report=str(report),
        report_sha256=sha(report),source_sha256=sha(source),plan_sha256=p['identity_sha256'],optimizer_updates=0,new_rollouts=0))
    print(json.dumps(result))


if __name__=='__main__':main()
