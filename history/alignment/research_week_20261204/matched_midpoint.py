"""Compare the three permanent 10k snapshots as their training allocations finish."""
import csv
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time

import torch

from teacher_mean_alignment.final_audit import checkpoint
from teacher_mean_alignment.train import checked
from teacher_mean_alignment.study_common import ARMS, BASE, read, sha, write
from .collect_progress import teacher_direction

HERE=Path(__file__).resolve().parent
OFFSET=10000


def save_table(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(arm,marker):
    plan=checked(arm)
    assert plan['identity_sha256']==marker['plan'] and marker['arm']==arm
    qref=read(BASE/'QUALIFICATION_VERIFIED.json')
    assert sha(qref['path'])==qref['sha256']
    q=read(qref['path'])['results'][arm]
    assert sha(q['updates_path'])==q['updates_sha256']
    with Path(q['updates_path']).open() as stream:
        updates=[json.loads(line) for line in stream]
    assert len(updates)==16
    sources={qref['path']:qref['sha256'],q['updates_path']:q['updates_sha256']}
    valid={}
    for ref in marker['history']:
        assert sha(ref['path'])==ref['sha256']
        segment=read(ref['path'])
        assert segment['arm']==arm and segment['plan']==plan['identity_sha256']
        assert segment['begin_update_offset']==len(updates) and segment['hot_restore_and_physical_action_exact']
        assert sha(segment['updates_path'])==segment['updates_sha256']
        sources[ref['path']]=ref['sha256'];sources[segment['updates_path']]=segment['updates_sha256']
        with Path(segment['updates_path']).open() as stream:
            updates.extend(json.loads(line) for line in stream)
        assert len(updates)==segment['end_update_offset']
        for val in segment['validation_files']:
            idx=int(Path(val['path']).stem.split('_')[-1])-10000
            assert sha(val['path'])==val['sha256'] and idx not in valid
            valid[idx]=val['path'];sources[val['path']]=val['sha256']
        if len(updates)==OFFSET:
            break
    assert len(updates)==OFFSET and set(valid)=={0,16,1000,2000,5000,10000}
    assert segment['coverage']['split']=='train' and segment['coverage']['unique_episodes']==308
    keys=[r['key'] for r in updates]
    assert len(set(keys))==OFFSET and set(keys)==set(segment['coverage']['windows'])
    for row,expected in zip(updates,plan['schedule'][:OFFSET],strict=True):
        assert row['step']==expected['index']+1 and row['key']==expected['reference']['key']
        assert (row['video'] is not None)==expected['future_video_all_valid']
    weights=segment['bundle']['permanent']
    payload=checkpoint(weights,plan,10000+OFFSET,False)
    assert not weights['exact_training_resume_available'] and not torch.cuda.is_initialized()
    sources[weights['path']]=weights['sha256']
    import hashlib
    return dict(arm=arm,sources=sources,validation=valid,permanent_checkpoint=weights,
                full_precision_tensors=len(payload['parameters']),global_step=20000,unique_windows=OFFSET,
                ordered_keys_sha256=hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest(),
                training_episodes=308,valid_video_updates=sum(r['video'] is not None for r in updates))


def compare(out,reports):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    assert len({r['ordered_keys_sha256'] for r in reports.values()})==1
    assert len({r['valid_video_updates'] for r in reports.values()})==1
    offsets=[0,16,1000,2000,5000,10000]
    direction_rows,contrasts=teacher_direction(reports,offsets)
    save_table(out/'teacher_direction_by_episode.csv',direction_rows)
    save_table(out/'teacher_direction.csv',contrasts)
    rows=[];pairs=[];windows={};ids=None
    for arm,report in reports.items():
        for n in offsets:
            v=read(report['validation'][n])
            keys=[(r['episode'],r['index'],r['key']) for r in v['windows']]
            if ids is None:ids=keys
            assert ids==keys and len(set(keys))==len(keys)==142 and v['episodes']==71
            assert set(Counter(r[0] for r in keys).values())=={2}
            assert v['action_fm']==mean(r['action_fm'] for r in v['windows']) and v['action_mae']==mean(r['mae'] for r in v['windows'])
            windows[arm,n]=v['windows']
            rows.append(dict(arm=arm,updates=n,action_fm=v['action_fm'],normalized_action_mae=v['action_mae'],
                             teacher_mse_external=v['teacher_mean_MSE'][0],teacher_mse_wrist=v['teacher_mean_MSE'][1]))
    for control in ('mean_none','mean_task'):
        for n in (5000,10000):
            eps=defaultdict(list)
            for a,b in zip(windows['mean_teacher',n],windows[control,n],strict=True):
                eps[a['episode']].append(a['mae']-b['mae'])
            pairs.extend(dict(control=control,updates=n,episode=e,teacher_minus_control_MAE=mean(ds)) for e,ds in sorted(eps.items()))
    save_table(out/'clean_validation.csv',rows);save_table(out/'paired_action_errors.csv',pairs)
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for ax,(key,title) in zip(axes.flat,[('action_fm','Action flow-matching loss'),('normalized_action_mae','Normalized action MAE'),
                                     ('teacher_mse_external','Teacher MSE · external camera'),('teacher_mse_wrist','Teacher MSE · wrist camera')]):
        for arm,name in zip(ARMS,('No new alignment','Task mean','V-JEPA2 mean'),strict=True):
            group=[r for r in rows if r['arm']==arm]
            ax.plot([r['updates'] for r in group],[r[key] for r in group],'-o',label=name,markersize=3)
        ax.set(xlabel='New optimizer updates',ylabel=title);ax.grid(alpha=.2)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Matched clean validation · 142 windows / 71 episodes')
    fig.savefig(out/'matched_validation.png',dpi=180);plt.close(fig)
    lines=['# 三组共同完成新增 10,000 步','',
        '每组按相同次序使用 10,000 个不同的 clean 训练窗口，覆盖 308 条示范。永久快照中的 336 个可训练张量均为有限 FP32。验证使用独立的 71 条示范，每条两个窗口。','',
        '| 设置 | 动作流匹配损失 | 动作 MAE | 外部教师 MSE | 腕部教师 MSE |','|---|---:|---:|---:|---:|']
    labels=dict(mean_none='无新增对齐',mean_task='任务均值',mean_teacher='V-JEPA2 均值')
    for r in rows:
        if r['updates']==OFFSET:
            lines.append(f"| {labels[r['arm']]} | {r['action_fm']:.8f} | {r['normalized_action_mae']:.8f} | {r['teacher_mse_external']:.6f} | {r['teacher_mse_wrist']:.6f} |")
    for control in ('mean_none','mean_task'):
        values=[r['teacher_minus_control_MAE'] for r in pairs if r['control']==control and r['updates']==OFFSET]
        wrist=next(r for r in contrasts if r['control']==control and r['camera']=='wrist' and r['new_updates']==OFFSET)
        lines.append(f"\n相对{labels[control]}，教师组在 {sum(x<0 for x in values)}/71 条示范的平均动作 MAE 更低，{wrist['positive_episodes']}/71 条的腕部表示沿教师方向移动。")
    lines+=['','此处验证只衡量 clean 动作与表示。闭环评测仍使用预定的 20,000 步终点。','',
            '[实测曲线](matched_validation.png) · [原始指标](clean_validation.csv) · [逐示范配对](paired_action_errors.csv)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    out=HERE/('matched_midpoint_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    reports={}
    while len(reports)<len(ARMS):
        for arm in ARMS:
            if arm in reports:continue
            marker=read(BASE/f'{arm}_resume.json')
            if marker['end_update_offset']<OFFSET:
                try:
                    result=subprocess.run(['sacct','-X','-n','-P','-j',marker['job'],'-o','State,ExitCode'],capture_output=True,text=True,timeout=45)
                except subprocess.TimeoutExpired:
                    continue
                if result.returncode==0:
                    states=[x.split('|')[0].split()[0] for x in result.stdout.splitlines() if x.strip()]
                    if states and states[-1] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
                        raise RuntimeError(f"{arm} stopped before its midpoint: {states[-1]}")
                continue
            reports[arm]=audit(arm,marker)
            write(out/f'{arm}.json',reports[arm])
            print('Verified permanent checkpoint',arm,flush=True)
        if len(reports)<len(ARMS):time.sleep(60)
    compare(out,reports)
    write(out/'completed.json',dict(matched_step=OFFSET,job=os.environ['SLURM_JOB_ID'],
        checked_arms={a:sha(out/f'{a}.json') for a in ARMS},figure_sha256=sha(out/'matched_validation.png'),
        new_updates_by_this_analysis=0,new_rollouts=0))


if __name__=='__main__':
    main()
