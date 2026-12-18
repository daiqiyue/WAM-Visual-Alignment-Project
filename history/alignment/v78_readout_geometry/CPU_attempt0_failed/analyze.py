"""CPU integrity and idealized readout-space geometry, retaining all time/view data."""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from v33.common import ROOT, SHARED, digest, now, sha, write
from .solver import solve,numerical_checks

BASE=ROOT/'alignment/v78_readout_geometry'


def losses(prediction,target):
    difference=prediction-target
    absolute=np.abs(difference)
    smooth=np.where(absolute<1,.5*difference*difference,absolute-.5).mean(axis=-1)
    cosine=(prediction*target).sum(axis=-1)/(np.maximum(np.linalg.norm(prediction,axis=-1),1e-8)
        *np.maximum(np.linalg.norm(target,axis=-1),1e-8))
    return dict(MSE=(difference*difference).mean(axis=-1),auxiliary=smooth+1-cosine,cosine=cosine)


def main():
    torch.set_num_threads(4)
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    analysis=json.loads((BASE/'analysis_plan.json').read_text())
    assert analysis['identity_sha256']==digest({k:v for k,v in analysis.items() if k!='identity_sha256'})
    assert analysis['GPU_plan_sha256']==p['identity_sha256']
    for plan in [p,analysis]:
        for f,expected in plan['sources'].items():
            assert sha(ROOT/f)==expected,f
    receipt=json.loads((BASE/'submission.json').read_text())
    job=str(receipt['GPU_job'])
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,
        '-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    terminal=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==job)
    assert terminal[1:3]==['COMPLETED','0:0']
    pointer=json.loads((BASE/'GPU_completed.json').read_text())
    assert sha(pointer['result'])==pointer['sha256']
    capture=json.loads(Path(pointer['result']).read_text())
    assert capture['plan_sha256']==p['identity_sha256'] and capture['resources']['job']==job
    assert capture['new_training_updates']==capture['new_rollouts']==0
    assert capture['model_weights_unchanged'] and capture['readout_unchanged']
    assert capture['reference_exact_all16'] and capture['all8actual_action_memories_equal_H17']
    assert capture['native_C0_parity']['normalized_actions_bitexact']
    assert sha(capture['data_file'])==capture['data_sha256']
    assert sha(p['readout'])==p['readout_sha256']
    checks=numerical_checks()
    data=np.load(capture['data_file'],allow_pickle=False)
    z=data['normalized_inputs'].astype(np.float64)
    native=data['native_BF16_predictions'].astype(np.float64)
    target=data['teacher_targets'].astype(np.float64)
    window=data['window_for_observation']
    assert z.shape==(16,2,2,64,2048) and native.shape==(16,2,2,64,1024)
    assert target.shape==(4,2,2,64,1024)
    assert window.tolist()==[i//4 for i in range(16)]
    assert np.isfinite(z).all() and np.isfinite(target).all() and np.isfinite(native).all()
    assert np.abs(z.mean(-1)).max()<1e-4
    assert np.abs((z*z).sum(-1)-2048).max()<.05
    state=torch.load(p['readout'],map_location='cpu',weights_only=False)['state_dict']
    weight=state['linear.weight'].double().numpy()
    bias=state['linear.bias'].double().numpy()
    assert weight.shape==(1024,2048) and bias.shape==(1024,)
    # FP32-parameter map evaluated in FP64, NOT a changed policy forward.
    continuous=z@weight.T+bias
    oracle=solve(weight,bias,target.reshape(-1,1024))
    floors=oracle['floor'].reshape(4,2,2,64)
    required=oracle['required_norm2'].reshape(4,2,2,64)
    active=oracle['active'].reshape(4,2,2,64)
    native_losses=losses(native,target[window])
    continuous_losses=losses(continuous,target[window])
    assert np.all(floors[window]<=continuous_losses['MSE']+1e-5), 'Bound exceeds an observed feasible continuous input'
    assert abs(float(native_losses['auxiliary'].mean())-capture['native_auxiliary_mean'])<2e-6
    assert [r['sample'] for r in capture['rows']]==[p['train_samples'][str(i)] for i in p['train_indices'] for _ in range(4)]
    rows=[]
    for observation in range(16):
        for time,time_name in enumerate(['current','near_future']):
            for camera,view in enumerate(['external','wrist']):
                selection=(observation,time,camera)
                index=(int(window[observation]),time,camera)
                rows.append(dict(observation=observation,window=int(window[observation]),
                    sample=capture['rows'][observation]['sample'],noise_seed=capture['rows'][observation]['noise_seed'],
                    time=time_name,camera=view,native_MSE=float(native_losses['MSE'][selection].mean()),
                    continuous_MSE=float(continuous_losses['MSE'][selection].mean()),
                    native_auxiliary=float(native_losses['auxiliary'][selection].mean()),
                    native_cosine=float(native_losses['cosine'][selection].mean()),
                    continuous_auxiliary=float(continuous_losses['auxiliary'][selection].mean()),
                    ideal_MSE_floor=float(floors[index].mean()),
                    required_norm_ratio_median=float(np.median(np.sqrt(required[index]/2048))),
                    fraction_norm_constraint_active=float(active[index].mean()),
                    native_vs_continuous_prediction_MSE=float(((native[selection]-continuous[selection])**2).mean())))
    target_rows=[]
    for w in range(4):
        for t,time_name in enumerate(['current','near_future']):
            for c,view in enumerate(['external','wrist']):
                for patch in range(64):
                    index=(w,t,c,patch)
                    target_rows.append(dict(window=w,sample=p['train_samples'][str(p['train_indices'][w])],
                        time=time_name,camera=view,patch=patch,teacher_norm=float(np.linalg.norm(target[index])),
                        ideal_MSE_floor=float(floors[index]),required_norm_ratio=float(np.sqrt(required[index]/2048)),
                        norm_constraint_active=bool(active[index])))
    groups=[]
    for time_name in ['current','near_future']:
        for view in ['external','wrist']:
            selected=[r for r in rows if r['time']==time_name and r['camera']==view]
            groups.append(dict(time=time_name,camera=view,
                **{key:float(np.mean([r[key] for r in selected])) for key in ['native_MSE','continuous_MSE',
                    'native_auxiliary','native_cosine','continuous_auxiliary','ideal_MSE_floor',
                    'fraction_norm_constraint_active','native_vs_continuous_prediction_MSE']}))
    output=Path(capture['data_file']).parent.parent/'results'
    output.mkdir(exist_ok=False)
    for name,values in [('observations.csv',rows),('targets.csv',target_rows),('time_view_summary.csv',groups)]:
        with (output/name).open('x') as stream:
            writer=csv.DictWriter(stream,fieldnames=values[0].keys())
            writer.writeheader();writer.writerows(values)
    eigen=oracle['eigenvalues']
    np.save(output/'centered_readout_eigenvalues.npy',eigen)
    positive=eigen[eigen>np.finfo(float).eps*max(1.,eigen.max())*1024]
    result=dict(status='completed_GPU_CPU_verified',utc=now(),GPU_job=int(job),
        allocated_GPU_seconds=int(terminal[3]),allocation=terminal[4],
        GPU_plan_sha256=p['identity_sha256'],analysis_plan_sha256=analysis['identity_sha256'],
        capture_sha256=pointer['sha256'],data_sha256=capture['data_sha256'],
        numerical_checks=checks,readout_shape=[1024,2048],numerical_rank=len(positive),
        largest_singular_value=float(np.sqrt(eigen.max())),
        smallest_numerically_retained_singular_value=float(np.sqrt(positive.min())) if len(positive) else None,
        squared_norm_budget=2048,groups=groups,
        raw_observation_rows=len(rows),unique_target_rows=len(target_rows),
        unique_training_windows=4,noise_observations=16,new_training_updates=0,new_rollouts=0,
        native_auxiliary_mean=float(native_losses['auxiliary'].mean()),reference_auxiliary_mean=capture['native_auxiliary_mean'],
        limitations='Ideal continuous FP32-parameter norm-ball MSE floor, computed inFP64. '
        'Not a bound on BF16 quantized output, neural attainable features, or trained SmoothL1+cosine loss. '
        'Four training windows, not16demonstrations or1024independentexperiments; no OOD control result.')
    write(output/'summary.json',result)
    if not (BASE/'results').exists():
        (BASE/'results').symlink_to(output,target_is_directory=True)
    write(BASE/'CPU_verified.json',dict(status='completed',utc=now(),summary=str(output/'summary.json'),
                                       summary_sha256=sha(output/'summary.json'),GPU_job=int(job)))
    write(BASE/'status.json',dict(status='completed_GPU_CPU_readonly',GPU_job=int(job),new_training_updates=0,new_rollouts=0))
    text=['# 固定语义读出：实际目标与理想连续映射范围', '',
        '完整C0、4个clean训练窗/16噪声观察；实际readout输入及auxiliary逐项复现已完成v76起点。0优化器更新、0闭环。', '',
        '| 时间 | 相机 | 原BF16 MSE | 连续映射MSE | 理想连续MSE下界 | 范数约束活跃比例 |',
        '|---|---|---:|---:|---:|---:|']
    for row in groups:
        text.append('| {time} | {camera} | {native_MSE:.6f} | {continuous_MSE:.6f} | '
                    '{ideal_MSE_floor:.6f} | {fraction_norm_constraint_active:.1%} |'.format(**row))
    text += ['',result['limitations'],'',
        '下界允许每个patch任意选择符合LayerNorm范数的输入，是乐观几何参照；有空间不证明模型能学会。',
        '原BF16与连续参考差异不能独自证明BF16是训练问题根因。MSE不是原辅助loss，不能将此下界称为总loss平台。',
        '全部时间/相机/窗口和patch记录保留，不据本分析自动更改教师、head、精度、gain或主训练。']
    (BASE/'findings.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
