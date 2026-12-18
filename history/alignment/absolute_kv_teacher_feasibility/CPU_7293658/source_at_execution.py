"""Episode-grouped clean ridge readout; never optimize or score a policy."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import BASE, ROOT, SHARED, CAP, ASSETS, RESERVATION, checked, read, write, sha, digest, admission, du


def factor(train_x, train_y, train_task, test_x, test_y, test_task):
    """All means/scales fitted only inside the relevant training fold."""
    tx = np.stack([train_x[train_task==task].mean(0) for task in range(10)])
    ty = np.stack([train_y[train_task==task].mean(0) for task in range(10)])
    x = train_x-tx[train_task]; y = train_y-ty[train_task]
    sx = np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-6)
    sy = np.maximum(np.sqrt(np.mean(y*y,axis=0)),1e-6)
    x = x/sx; y = y/sy
    test = (test_x-tx[test_task])/sx
    truth = (test_y-ty[test_task])/sy
    gram = x @ x.T / x.shape[1]
    eig, vectors = np.linalg.eigh(gram)
    eig = np.maximum(eig,0)
    left = test @ x.T @ vectors / x.shape[1]
    right = vectors.T @ y
    return dict(eig=eig,left=left,right=right,truth=truth,
                x=x,sx=sx,sy=sy,task_x=tx,task_y=ty,vectors=vectors)


def errors(fitted, ridge):
    prediction = fitted['left'] @ (fitted['right']/(fitted['eig'][:,None]+ridge))
    error = (prediction-fitted['truth'])**2
    base = fitted['truth']**2
    return error,base


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = checked(); pointer = read(BASE/'GPU_COMPLETED.json')
    assert sha(pointer['path'])==pointer['sha256']
    record=read(pointer['path'])
    assert record['status']=='completed_frozen_clean_means_extraction'
    assert record['plan']==p['identity_sha256'] and record['C0_all142_validation_action_FM_exact']
    asset=record['feature_asset']; assert sha(asset['path'])==asset['sha256']
    state=subprocess.check_output(['sacct','-X','-n','-P','-j',pointer['job'],
        '-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True)
    assert pointer['job']+'|COMPLETED|0:0|' in state
    out=BASE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    (out/'GPU_sacct.txt').write_text(state)
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    with np.load(asset['path'],allow_pickle=False) as archive:
        x=np.asarray(archive['teacher_mean'],dtype=np.float64)
        y0=np.asarray(archive['native_mean'],dtype=np.float64)
    assert x.shape==(1066,2,1024) and y0.shape[:4]==(1066,4,2,2)
    channels=y0.shape[-1]
    y=y0.transpose(0,2,1,3,4).reshape(1066,2,8*channels)
    n=924; samples=p['samples']; tasks=np.array([r['spec']['task_index'] for r in samples])
    episodes=np.array([r['spec']['episode_index'] for r in samples])
    train_episodes=sorted(set(episodes[:n])); val_episodes=sorted(set(episodes[n:]))
    assert len(train_episodes)==308 and len(val_episodes)==71 and not set(train_episodes)&set(val_episodes)
    fold_by_episode={}
    for task in range(10):
        group=sorted(set(episodes[:n][tasks[:n]==task]),key=lambda e:digest([p['fold_seed'],int(e)]))
        fold_by_episode.update({int(e):ordinal%5 for ordinal,e in enumerate(group)})
    folds=np.array([fold_by_episode[int(e)] for e in episodes[:n]])
    for e in train_episodes: assert len(set(folds[episodes[:n]==e]))==1
    grid=p['ridge_grid']; cv=np.zeros((len(grid),n,2)); cb=np.zeros((n,2))
    for fold in range(5):
        train=folds!=fold;test=~train
        for view in range(2):
            fitted=factor(x[:n,view][train],y[:n,view][train],tasks[:n][train],
                          x[:n,view][test],y[:n,view][test],tasks[:n][test])
            for j,ridge in enumerate(grid):
                err,base=errors(fitted,ridge)
                cv[j,test,view]=err.mean(-1);cb[test,view]=base.mean(-1)
        print('EPISODE_TRAIN_CV_FOLD',fold,'COMPLETED',flush=True)
    scores=cv.mean((1,2))/cb.mean()
    chosen=min(range(len(grid)),key=lambda j:(scores[j],-grid[j]));ridge=grid[chosen]
    permutation=np.arange(n);random=np.random.default_rng(20261124)
    for task in range(10):
        group=np.flatnonzero(tasks[:n]==task);permutation[group]=random.permutation(group)
    final=[];baseline=[];shuffled=[];coefficients={}
    for view in range(2):
        fitted=factor(x[:n,view],y[:n,view],tasks[:n],x[n:,view],y[n:,view],tasks[n:])
        err,base=errors(fitted,ridge)
        final.append(err.reshape(142,4,2,channels).mean(-1))
        baseline.append(base.reshape(142,4,2,channels).mean(-1))
        # Store exact FP64 fitted readout, not a cast policy checkpoint.
        coef=fitted['x'].T @ (fitted['vectors'] @ (fitted['right']/(fitted['eig'][:,None]+ridge))) / 1024
        direct=((x[n:,view]-fitted['task_x'][tasks[n:]])/fitted['sx']) @ coef
        spectral=fitted['left'] @ (fitted['right']/(fitted['eig'][:,None]+ridge))
        np.testing.assert_allclose(direct,spectral,rtol=1e-7,atol=1e-7)
        for name,value in [('coef',coef),('task_x',fitted['task_x']),('task_y',fitted['task_y']),
                           ('x_scale',fitted['sx']),('y_scale',fitted['sy'])]:
            coefficients[f'view{view}_{name}']=value
        broken=factor(x[:n,view][permutation],y[:n,view],tasks[:n],x[n:,view],y[n:,view],tasks[n:])
        wrong,_=errors(broken,ridge);shuffled.append(wrong.reshape(142,4,2,channels).mean(-1))
    final,baseline,shuffled=(np.stack(a,axis=1) for a in (final,baseline,shuffled))
    assert final.shape==baseline.shape==shuffled.shape==(142,2,4,2)
    per_episode=[]
    for episode in val_episodes:
        mask=episodes[n:]==episode
        assert int(mask.sum())==2
        per_episode.append(dict(episode=int(episode),task=int(tasks[n:][mask][0]),
          model=final[mask].mean((0,2,3)),baseline=baseline[mask].mean((0,2,3)),
          shuffled=shuffled[mask].mean((0,2,3))))
    model=np.stack([r['model'] for r in per_episode]);base=np.stack([r['baseline'] for r in per_episode])
    wrong=np.stack([r['shuffled'] for r in per_episode]); views=[]
    random=np.random.default_rng(640071)
    indices=random.integers(0,71,size=(2000,71))
    intervals=(model[indices].mean(1)/base[indices].mean(1))
    for view,label in enumerate(('external','wrist')):
        views.append(dict(view=label,teacher_MSE=float(model[:,view].mean()),
          task_mean_MSE=float(base[:,view].mean()),shuffled_teacher_MSE=float(wrong[:,view].mean()),
          relative_MSE=float(model[:,view].mean()/base[:,view].mean()),
          within_task_variance_explained=float(1-model[:,view].mean()/base[:,view].mean()),
          descriptive_episode_bootstrap95_relative_MSE=np.quantile(intervals[:,view],[.025,.975]).tolist(),
          episodes_better_than_task_mean=int((model[:,view]<base[:,view]).sum()),
          episodes_better_than_shuffled=int((model[:,view]<wrong[:,view]).sum())))
    rows=[]
    for ordinal,sample in enumerate(samples[n:]):
        for view,label in enumerate(('external','wrist')):
            for layer in range(4):
                for kind,name in enumerate(('k','v')):
                    rows.append(dict(index=sample['index'],episode=sample['spec']['episode_index'],
                        task=sample['spec']['task_index'],frame=sample['spec']['frame'],view=label,
                        reader=layer+4,kind=name,teacher_MSE=float(final[ordinal,view,layer,kind]),
                        task_mean_MSE=float(baseline[ordinal,view,layer,kind]),
                        shuffled_teacher_MSE=float(shuffled[ordinal,view,layer,kind])))
    with (out/'all_validation_readouts.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(out/'training_folds.json',dict(folds=folds.tolist(),episodes=episodes[:n].tolist(),
      ridge_grid=grid,CV_relative_MSE=scores.tolist(),chosen_ridge=ridge,
      selection='Training episode folds only. No validation/Plus score used.'))
    local=Path('/tmp')/('researcher_absolute_kv_fit_'+os.environ['SLURM_JOB_ID']+'.npz.partial')
    with local.open('xb') as stream:np.savez_compressed(stream,**coefficients)
    # This is a frozen diagnostic regression asset, not a policy checkpoint.
    with admission() as capacity:
        write(out/'capacity_before_readout.json',capacity)
        assert du(ASSETS)+local.stat().st_size+4096 <= RESERVATION
        target=ASSETS/('CPU_'+os.environ['SLURM_JOB_ID']+'_fitted_readout.npz')
        temp=target.with_suffix('.npz.partial');assert not target.exists() and not temp.exists()
        shutil.copyfile(local,temp);assert sha(temp)==sha(local);temp.replace(target)
        assert du(ASSETS)<=RESERVATION and du(SHARED)<=CAP
    local.unlink()  # Only this newly created /tmp staging file, after SHA verification.
    gate=all(v['teacher_MSE']<v['task_mean_MSE'] and v['teacher_MSE']<v['shuffled_teacher_MSE'] for v in views)
    summary=dict(status='completed_clean_readout_feasibility',CPU_job=os.environ['SLURM_JOB_ID'],
      GPU_job=pointer['job'],plan=p['identity_sha256'],chosen_ridge=ridge,training_CV_relative_MSE=scores.tolist(),
      train_windows=924,train_episodes=308,validation_windows=142,validation_episodes=71,
      views=views,feasibility_gate=gate,noise_repeats=record['noise_repeats'],
      fitted_readout=dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target)),
      inputs={str(BASE/'plan.json'):sha(BASE/'plan.json'),pointer['path']:pointer['sha256'],asset['path']:asset['sha256']},
      retained_policy_updates=0,new_rollouts=0,Plus_inputs=0,automatic_policy_training=False,
      scope='Clean held-out predictability of current action-readout means, not OOD control or proof of a failure cause. One common pretrained policy; ridge fitted by train-only episode CV.')
    write(out/'summary.json',summary)
    lines=['# 当前视觉键值均值能否由V-JEPA2预测', '',
      '冻结共同v18410k策略和现有V-JEPA2。924个clean训练窗来自308独立episodes，三个阶段同episode不拆入不同CV折；142验证窗来自71个独立episodes。没有Plus输入或策略更新。', '',
      '目标是动作后四读取层、现有8×8配准位置的当前K/V均值，取值在去均值前；它不是完整14×14栅格均值，也不是未来动态表示。只保存均值统计，不缓存所有多层空间hidden states。', '',
      f'共享ridge由训练episode五折选为{ridge}；全部候选CV相对MSE：{json.dumps(scores.tolist())}。各折的任务均值、尺度均只由该折训练episodes拟合，独立验证不选参数。', '',
      '| 视角 | 对任务均值参照的相对MSE | 解释的任务内方差 | 胜过任务均值的episodes | 胜过乱配教师的episodes |',
      '|---|---:|---:|---:|---:|']
    for v in views:
        lines.append(f"|{v['view']}|{v['relative_MSE']:.6f}|{100*v['within_task_variance_explained']:.2f}%|{v['episodes_better_than_task_mean']}/71|{v['episodes_better_than_shuffled']}/71|")
    lines += ['',f'预固定可学性门槛：{gate}。该门槛仅支持考虑后续方法，不自动开始策略训练。', '',
      '原C0全部142窗口的动作FM逐值复现、观察钩子不改原loss、完整trainable/AdamW/RNG保持；冻结教师只读当前和过去。20个相同窗口的第二次未来噪声测量不是20条新示范，完整噪声敏感性在summary.json。', '',
      '回归资产保留完整FP64系数/任务均值/尺度及SHA；它不是可执行机器人策略，也未进入现有评测。所有逐层/视角/键值验证点均在CSV，episode bootstrap仅为描述区间。没有把可预测性或特征误差当作OOD控制收益。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'LATEST.json',dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],
      summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    print('ABSOLUTE_KV_CLEAN_READOUT_COMPLETED',json.dumps(views),flush=True)


if __name__=='__main__':main()
