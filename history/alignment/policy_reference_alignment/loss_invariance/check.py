"""Numerical scope of the existing loss, not an actual-policy/OOD intervention."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import torch
    from policy_reference_alignment.common import ROOT,write,sha
    from v97_temporal_correspondence.objective import native_fields
    from v506_paired_visual_readout.objective import paired_loss
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(20261124)
    rand=lambda *shape:torch.randn(*shape,generator=gen)
    dimension=32
    keys=rand(1,784,dimension).requires_grad_();values=rand(1,784,dimension).requires_grad_()
    teacher=rand(1,2,64,dimension).requires_grad_();queries=rand(1,8,dimension)
    def auxiliary(k,v):return paired_loss(native_fields(k)[:,0],native_fields(v)[:,0],teacher)
    def attention(k,v):return torch.softmax(queries@k.transpose(-1,-2)/dimension**.5,-1)@v
    base=auxiliary(keys,values);base_attention=attention(keys,values).detach()
    kg,vg,tg=torch.autograd.grad(base,(keys,values,teacher),allow_unused=True)
    assert tg is None and torch.count_nonzero(kg[:,392:])==0 and torch.count_nonzero(vg[:,392:])==0
    def transform(raw,offset=None,scale=1.,rotation=None):
        result=raw.detach().clone().reshape(1,2,14,2,14,dimension)
        current=result[:,0]*scale
        if rotation is not None:current=current@rotation
        if offset is not None:current=current+offset[None,None,:,None,:]
        result[:,0]=current
        result=result.reshape(1,784,dimension)
        assert torch.equal(result[:,392:],raw.detach()[:,392:])
        return result
    key_offset=.75*rand(2,dimension);value_offset=.75*rand(2,dimension)
    rk=torch.linalg.qr(rand(dimension,dimension)).Q;rv=torch.linalg.qr(rand(dimension,dimension)).Q
    conditions={
        'unchanged':(keys.detach(),values.detach()),
        'current_per_view_key_offset':(transform(keys,key_offset),values.detach()),
        'current_per_view_value_offset':(keys.detach(),transform(values,value_offset)),
        'current_per_view_both_offsets':(transform(keys,key_offset),transform(values,value_offset)),
        'positive_current_key_value_scales':(transform(keys,scale=1.7),transform(values,scale=.6)),
        'independent_current_key_value_rotations':(transform(keys,rotation=rk),transform(values,rotation=rv)),
    }
    rows=[]
    for name,(k,v) in conditions.items():
        loss=float(auxiliary(k,v));rms=float((attention(k,v)-base_attention).square().mean().sqrt())
        delta=abs(loss-float(base))
        assert delta<2e-5,(name,delta)
        if name!='unchanged':assert rms>1e-4,(name,rms)
        rows.append(dict(condition=name,paired_KL=loss,absolute_KL_difference=delta,
            standard_attention_output_RMS_difference=rms,future_keys_values_bitwise_unchanged=True))
    sums={}
    for name,gradient in [('key',kg),('value',vg)]:
        summed=gradient.reshape(1,2,14,2,14,dimension)[:,0].sum((1,3))
        relative=float(summed.norm()/gradient.norm())
        assert relative<2e-5
        sums[name]=dict(current_per_view_spatial_gradient_sum_norm=float(summed.norm()),
            relative_to_all_gradient_norm=relative,future_direct_gradient_nonzeros=0)
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    result=dict(status='completed_CPU_loss_invariance_and_standard_attention_check',
        CPU_job=os.environ['SLURM_JOB_ID'],utc=datetime.now(timezone.utc).isoformat(),
        synthetic_seed=20261124,actual_existing_loss_functions=True,
        synthetic_native_geometry=dict(tokens=784,current=392,future=392,cameras=2,grid_per_view=[14,14],channels=dimension),
        conditions=rows,mean_direction_gradient=sums,teacher_detached=True,
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),
            ROOT/'alignment/v97_temporal_correspondence/objective.py',ROOT/'alignment/v506_paired_visual_readout/objective.py']},
        new_training_updates=0,new_rollouts=0,GPU_calls=0,Shared_writes=0,
        scope='Synthetic CPU tensors and ordinary single-head attention, not the trained action DiT or a measured OOD cause. Centering/scaling/rotation are analytical invariances, not deployable fixes.',
        interpretation='The existing relation objective cannot identify per-view current mean, positive scale, or channel basis. Those changes can alter ordinary attention while leaving this loss unchanged. Parameter coupling and the action/reference losses can indirectly constrain them; no claim that actual feature means never change.')
    write(out/'summary.json',result)
    text=['# 当前K/V关系loss的可辨识范围：CPU数值检查','',
        '使用当前真实损失函数，输入为固定合成CPU张量；不是实际策略干预、不是OOD失败根因证明。',
        '保留两相机当前392和未来392个位置，只改变当前；全部未来K/V逐值不变。',
        '', '| 条件 | 关系KL | KL变化绝对值 | 普通attention输出RMS变化 |','|---|---:|---:|---:|']
    for row in rows:text.append(f"| {row['condition']} | {row['paired_KL']:.8g} | {row['absolute_KL_difference']:.3g} | {row['standard_attention_output_RMS_difference']:.6g} |")
    text += ['', '损失按每个视角减去patch均值、归一化并比较关系矩阵，因此不能直接约束该视角当前的共同均值、正尺度和通道基底。',
        '普通attention在相同变化下可以改变。当前主动作loss及固定参考可对这些方向间接施加约束；共享参数也可能间接改变均值。',
        '这只限定“验证alignment loss更低”能够支持的解释，不代表真实策略已出现这些变换或它们解释了背景失败。',
        '当前两组固定训练和开发评测保持不变。后续若验证绝对表示的新方案，应保留对应对照并实际测试控制，不能将本CPU检查算作成功率收益。']
    (out/'findings.md').write_text('\n'.join(text)+'\n')
    write(HERE/'LATEST.json',dict(CPU_job=os.environ['SLURM_JOB_ID'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    print('ACTUAL_RELATION_LOSS_INVARIANCES_CPU_VERIFIED',json.dumps(rows),flush=True)


if __name__=='__main__':main()
