"""Export all measured clean fitting points, without selecting a success story."""
import csv,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,write,sha,now,digest

BASE=ROOT/'alignment/v86_fit_review'
NAMES={'joint_reference':'Joint / pretrained head','fixed_nonhead_reference':'Fixed input / pretrained head','fixed_nonhead_random':'Fixed input / scratch head'}
COLORS={'joint_reference':'#60666e','fixed_nonhead_reference':'#2070b4','fixed_nonhead_random':'#df8528'}


def main():
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    source=ROOT/'alignment/v86_stable_input_fit/completed.json';proof=json.loads(source.read_text())
    assert proof['status']=='completed_all_GPU_CPU_verified' and proof['plan_sha256']==p['training_plan_sha256']
    assert proof['total_retained_optimizer_updates']==1536 and proof['new_rollouts']==0
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(5_000_000)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=SHARED/'assets/cosmos_visual_alignment/v86_stable_input_fit/review'/stamp;out.mkdir(parents=True,exist_ok=False)
    all_points=[];numbers={};jobs=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for name in p['conditions']:
        d=proof['results'][name];receipt=json.loads((ROOT/'alignment/v86_stable_input_fit'/(name+'_GPU_completed.json')).read_text())
        actual=json.loads((Path(receipt['results'])/'completed.json').read_text())
        assert sha(Path(receipt['results'])/'completed.json')==receipt['source_sha256']
        points=d['offline_measurements'];assert [q['step'] for q in points]==[0,16,64,128,256,512]
        jobs.append(int(d['GPU_job']));x=[q['step'] for q in points]
        for ax,split in zip(axes,['train','validation']):
            y=[q[split]['mean_action_FM_loss'] for q in points];assert all(np.isfinite(y)) and min(y)>0
            ax.plot(x,y,'o-',lw=2,ms=4,color=COLORS[name],label=NAMES[name])
            for q in points:all_points.append(dict(condition=name,step=q['step'],split=split,windows=q[split]['windows'],mean_action_FM_loss=q[split]['mean_action_FM_loss']))
        rows=[json.loads(v) for v in (Path(receipt['results'])/'updates.jsonl').read_text().splitlines()]
        assert len(rows)==512
        numbers[name]=dict(train0=points[0]['train']['mean_action_FM_loss'],train512=points[-1]['train']['mean_action_FM_loss'],
            val0=points[0]['validation']['mean_action_FM_loss'],val512=points[-1]['validation']['mean_action_FM_loss'],
            val256=points[-2]['validation']['mean_action_FM_loss'],
            raw_minimum_measured_validation_step=min(points,key=lambda q:q['validation']['mean_action_FM_loss'])['step'],
            checkpoint=d['checkpoint'],coverage=d['coverage'],fixed_nonhead=d['fixed_nonhead'],
            frozen_nonhead_unchanged=d['frozen_nonhead_unchanged'],
            retained_update_wall_seconds=sum(r['seconds'] for r in rows),GPU_job=d['GPU_job'])
    for ax,title in zip(axes,['Clean training window bank','Independent clean validation']):
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Action flow-matching loss (lower is better)')
        ax.set_yscale('log');ax.grid(True,alpha=.18);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Action-head learning with fixed versus changing inputs',fontsize=13)
    fig.savefig(out/'learning_curves.png',dpi=180);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
    with (out/'offline_points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(all_points[0]));w.writeheader();w.writerows(all_points)
    raw=subprocess.check_output(['sacct','-j',','.join(map(str,jobs)),'-n','-P','--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    (out/'sacct.txt').write_text(raw);accounts=[]
    for line in raw.splitlines():
        parts=line.split('|')
        if parts[0] in set(map(str,jobs)):
            assert parts[1]=='COMPLETED' and parts[2]=='0:0'
            accounts.append(dict(job=int(parts[0]),state=parts[1],exit_code=parts[2],allocated_GPU_seconds=int(parts[3]),allocation=parts[4]))
    assert len(accounts)==3
    total=sum(r['allocated_GPU_seconds'] for r in accounts)
    report_rows=[]
    for name,n in numbers.items():
        report_rows.append(f"| {NAMES[name]} | {n['train0']:.6f} → {n['train512']:.6f} | {n['val0']:.6f} → {n['val512']:.6f} | {n['val256']:.6f} → {n['val512']:.6f} |")
    text='''# 完整动作头固定输入拟合：真实512步结果

这不是视觉对齐效果或控制成功率。本轮只检查完整动作头的学习能力和输入侧共同更新的影响。所有方法使用clean LIBERO10、相同固定20训练窗口/20episodes、独立20验证窗口/10episodes，单seed，原动作架构、FP32主参数+BF16采样计算、噪声、时间/归一化不改。

| 条件 | 固定训练池FM（0→512） | 独立验证FM（0→512） | 最后两个验证测量点（256→512） |
|---|---:|---:|---:|
'''+ '\n'.join(report_rows)+f'''

原始检查点仅0/16/64/128/256/512；图中连线只连接实际测量点，纵轴为log，没有插值造出额外测量，也没有用平滑训练loss替代验证。逐步训练噪声与固定离线FM不同，不混作同一条曲线。最后两点变化不能单独证明收敛或平台。

参考头两组第0步必须逐窗口复现v84；两组固定非动作参数的最终值均与初始化精确一致。随机组原生完整163,548,680参数头独立随机初始化，视频和状态模块初始值相同；不是只训练LoRA。预训练参考头与从头训练并非相同先验，需分别报告。

冻结组仍计算原video FM，其对可更新参数导数为0，不反传；联合组action/video均反传。没有视觉教师、alignment loss、Plus训练数据、环境增强或动作创新量权重。冻结是受控warmup诊断，不能被当作AGRA实现或对齐收益。

保存的每组末端checkpoint包含真实optimizer/RNG并通过加载和动作重复检查。只有最终512的策略权重保存，较早测量点只有验证记录；不能把最低验证点说成已交付的最佳checkpoint。非零新Runtime恢复在v84已独立通过，本轮不冒称每组另做一次跨Runtime下一步重放。

数据曝光每组512次、20独立训练episodes，重复扩散4噪声是同一示范，不算4个独立样本。可用训练split308episodes/验证71episodes未在本轮全覆盖。C0发布模型见过libero_all。

本轮没有新rollout，没有clean/OOD成功率，不用loss下降直接宣称鲁棒性提升；既有native开发clean20/20与OOD53.3%/55.0%/56.7%历史结果不改。当前探索不涉及重跑v3final。

分配GPU总{total}秒（{total/3600:.4f}小时），含加载/验证/保存/锁等待；不是纯训练或纯神经推理时间。每组更新段wall另见numbers.json。Shared400GB检查通过，旧结果与失败记录保留。

后续决定须结合本轮全部验证曲线、训练覆盖和实际闭环证据，不能仅因某点较好自动扩步。任何正式视觉对齐都必须重新核验动作读取表示的梯度；固定输入对照本身不证明encoder alignment有效。
'''
    (out/'findings.md').write_text(text);write(out/'numbers.json',numbers);write(out/'GPU_accounting.json',dict(accounts=accounts,total_GPU_seconds=total,total_GPU_hours=total/3600))
    done=dict(status='completed_report',utc=now(),source=str(source),source_sha256=sha(source),training_plan_sha256=p['training_plan_sha256'],
          results=str(out),report=str(out/'findings.md'),figure=str(out/'learning_curves.png'),report_sha256=sha(out/'findings.md'),
          figure_sha256=sha(out/'learning_curves.png'),allocated_training_GPU_seconds=total,new_rollouts=0,capacity=capacity)
    write(BASE/'completed.json',done);print(json.dumps(done),flush=True)

if __name__=='__main__':main()
