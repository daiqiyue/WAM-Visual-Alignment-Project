"""Summarize the completed read-only measurements, retaining all negative evidence."""
import csv
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .prepare import ROOT,BASE,ASSETS,write,sha


def main():
    gpu=json.loads((BASE/'GPU_completed.json').read_text())
    mem=json.loads((BASE/'native_memory_completed.json').read_text())
    cpu=json.loads((BASE/'weights_cpu_completed.json').read_text())
    vals=json.loads((BASE/'validation_and_training_comparison.json').read_text())
    assert gpu['status']==mem['status']==cpu['status']=='completed'
    rows=mem['rows'];summary=[]
    for stage in ['C0','none20000']:
        for route in ['native_dense784','native_pooled32','learned32']:
            rr=[r for r in rows if r['stage']==stage and r['route']==route];assert len(rr)==20
            summary.append(dict(stage=stage,route=route,windows=len(rr),
                mean_FM_loss=float(np.mean([r['FM_loss'] for r in rr])),
                mean_sampled_normalized_MSE=float(np.mean([r['sampled_normalized_MSE'] for r in rr])),
                sampled_MSE_target_dtype='BF16-rounded native training action targets',
                memory_RMS=float(np.mean([r['memory']['rms'] for r in rr])),
                centered_energy_fraction=float(np.mean([r['memory']['centered_energy_fraction'] for r in rr])),
                mean_token_cosine=float(np.mean([r['memory']['mean_offdiagonal_cosine'] for r in rr])),
                effective_rank=float(np.mean([r['memory']['effective_rank'] for r in rr]))))
    with (BASE/'native_memory_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    allparity=all(r['parity']['production_vs_explicit_context_physical_exact'] and r['parity']['heads_removed_all_frozen_vs_training_physical_exact'] and r['parity']['train_eval_context_max_abs']==0 for a,r in gpu['models'].items() if a!='warm_baseline')
    replay={a:r['existing_initial_action_replay'] for a,r in gpu['models'].items()}
    allreplay=all(r['status']=='completed' and r['all_first_chunks_exact'] for r in replay.values())
    # Compare to the complete old validation records, not newly selected windows.
    reproduced={}
    for a,r in gpu['models'].items():
        file=ROOT/'alignment/v34/outputs/baseline_full_to20000_attempt0/warm_baseline/seed0/validation_20000.json' if a=='warm_baseline' else ROOT/f'alignment/v67_arps/outputs/{a}_main20000_attempt0/validation_20000.json'
        old={x['sample']:x for x in json.loads(file.read_text())['samples']}
        reproduced[a]=max(abs(x['FM_loss']-old[x['sample']]['action_loss']) for x in r['validation'])
    result=dict(status='completed',utc=datetime.now(timezone.utc).isoformat(),
        new_training_updates=0,new_closedloop_rollouts=0,all20_old_new_starts_exact=True,
        strict_training_deployment_parity=allparity,all40_existing_first_action_chunks_exact=allreplay,
        existing142_validation_reproduction_max_abs_by_model=reproduced,
        compact_models={a:dict(mean_FM_20windows=r['mean_FM_loss'],mean_sampled_MSE_20windows=r['mean_sampled_MSE'],
            parity=r.get('parity'),first_action_replay=r['existing_initial_action_replay']) for a,r in gpu['models'].items()},
        native_memory_substitution=summary,
        source_proofs={f:sha(BASE/f) for f in ['GPU_completed.json','native_memory_completed.json','weights_cpu_completed.json','validation_and_training_comparison.json','existing_records.json']},
        inference='memory substitution is offline diagnosis, not new trained policy or closedloop success rate',
        sampled_MSE_precision_note='memory probe uses BF16 action targets actually passed to native loss; main GPU audit uses original FP32 targets. Compare MSE within each protocol. FM definition is identical.',
        no_automatic_training=True)
    write(BASE/'audit_result.json',result)
    assets=ASSETS/'figures';assets.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4.3))
    labels=['Native 784','Pooled native 32','Learned 32'];colors=['#426a8c','#56a08c','#dd8c56']
    for panel,stage in enumerate(['C0','none20000']):
        rr=[x for x in summary if x['stage']==stage]
        axes[panel].bar(labels,[x['mean_FM_loss'] for x in rr],color=colors)
        axes[panel].set_yscale('log');axes[panel].set_title(stage+' | same head and video weights')
        axes[panel].set_ylabel('Validation action FM loss (log scale)')
        for i,x in enumerate(rr):axes[panel].text(i,x['mean_FM_loss']*1.12,f"{x['mean_FM_loss']:.4f}",ha='center',fontsize=9)
    aa=['warm_baseline','none','current','future'];means=[vals['models'][a]['mean_validation_FM'] for a in aa]
    axes[2].bar(['Old dense','32 none','32 current','32 future'],means,color=['#426a8c','#888888','#56a08c','#dd8c56'])
    axes[2].set_ylabel('Validation action FM loss (log scale)');axes[2].set_yscale('log');axes[2].set_title('Existing full 142-window validation')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='x',labelsize=9)
    fig.suptitle('Read-only interface diagnosis | zero training updates | offline metrics are not control success')
    fig.tight_layout();fig.savefig(assets/'interface_audit.png',dpi=160);fig.savefig(assets/'interface_audit.pdf');plt.close(fig)
    native20=next(x for x in summary if x['stage']=='none20000' and x['route']=='native_dense784')
    learned20=next(x for x in summary if x['stage']=='none20000' and x['route']=='learned32')
    pool20=next(x for x in summary if x['stage']=='none20000' and x['route']=='native_pooled32')
    lines=['# 32-token接口、动作训练与推理排错','',f"核对UTC：{result['utc']}。本轮0训练更新、0新增闭环rollout，旧权重、协议、结果保留。",'',
        f"主要发现：同一已训练无对齐20k checkpoint，保留全部视频和动作头权重，只把memory从学习32恢复为原生784，固定20窗动作FM从{learned20['mean_FM_loss']:.6f}降至{native20['mean_FM_loss']:.6f}（约{learned20['mean_FM_loss']/native20['mean_FM_loss']:.1f}倍）。当前证据主要指向压缩接口的表示兼容性与信息保留；训练/恢复/部署检查结果如下。恢复dense后的闭环成功率尚未运行，不能宣布clean已修复。",'',
        '## 已排查的工程问题','',
        '- 旧warm baseline和新三组20个clean案例初始物理状态、RGB/proprio及instruction完全相同。新失败均为真实520步超时。',
        '- 所有应训练的action/video LoRA、预测器及memory_projection均有实际参数变化，optimizer计数20000，训练参数FP32且finite；none监督头不更新符合无对齐对照。',
        f'- 新三组训练/推理context、显式native采样、移除监督头并冻结后的物理动作检查通过：{allparity}。',
        f'- 4个模型×10固定clean起点，已有第一段动作精确重放：{allreplay}。逐案例最大误差与hash见audit_result.json，不能外推成整条轨迹始终相同。',
        f'- 固定20验证窗重算FM相对历史记录最大差：{reproduced}。',
        '- 初次审计辅助函数的tuple解包错误只影响新增诊断；原日志、最小复现和独立修正版均保留，不影响v67旧训练/评测。','',
        '## 与之前clean好的基线比较','',
        '| 设置 | clean历史成功 | 完整142窗验证FM | 最后1000步训练FM均值 |','|---|---|---|---|']
    success={'warm_baseline':'20/20','none':'5/20','current':'12/20','future':'10/20'}
    for a in aa:
        v=vals['models'][a];lines.append(f"| {a} | {success[a]} | {v['mean_validation_FM']:.6f} | {v['last1000_train_mean_FM']:.6f} |")
    lines += ['', '新三组在同一142窗全部差于旧基线；训练末段的相同1000窗口也明显更差，因此不是只有评测端性能下降。FM loss并不直接等于闭环成功率。','',
        '旧路径：H17的784个current/future位置token，叠加不同深度的残差；残差输出零初始化，起点保留C0。',
        '新路径：H8/H17/H27直接选择current槽，经新13.79M预测器和1.05M投影形成32token，完全替换dense memory，没有恒等保留路径。上游video仍有future-noise slots，current隐藏状态也可与它们交互，不能说模型没有未来位置。',
        '两个系统都只微调原动作头Q/V LoRA（475136参数），并非完整重新训练action head。旧基线也用LoRA，所以不能把LoRA本身当作已证明的根因；关键是新系统同时完全更换了输入表示。新模块学习率/层路由/直接时间位置也有变化，非单一token数量实验。完整冻结native head为163073544参数（旧warm初始化total167793160减trainable4719616）；日志打印151922176只统计其中DiT core。','',
        '## 同一权重的原生/压缩memory对照','',
        '先锁定无对齐20k和C0，固定20验证窗。原生池化32保留两latent时间槽×两相机，各14×14池化至2×4；只替换输入memory，不更新权重。','',
        '| 阶段 | memory路径 | 动作FM | 采样动作归一化MSE | memory RMS | token cosine |','|---|---|---|---|---|---|']
    for x in summary:lines.append(f"| {x['stage']} | {x['route']} | {x['mean_FM_loss']:.6f} | {x['mean_sampled_normalized_MSE']:.6f} | {x['memory_RMS']:.3f} | {x['mean_token_cosine']:.4f} |")
    lines += ['', '这些是离线诊断输入，不是新训练方法的成功率。池化同时改变空间精度，不能据此断言32token足够完成全部任务；RMS/相似度/秩也不单独证明表示有用或无用。此表采样MSE按实际送给native loss的BF16舍入标签计算；主GPU审计按原始FP32标签计算，两批MSE不直接横向比较。FM定义一致。','',
        f"无对齐20k的原生784 memory RMS为{native20['memory_RMS']:.2f}，学习32为{learned20['memory_RMS']:.2f}，约差{native20['memory_RMS']/learned20['memory_RMS']:.1f}倍；测量位置都是交给原动作头的cross-attention context、在key/value投影之前。新32token之间差异的有效秩平均{learned20['effective_rank']:.2f}/最大31，池化32为{pool20['effective_rank']:.2f}。这是单次观察下跨token变化的秩，不是整个表示跨样本的信息量；不能说所有token相同或不随输入变化。",'',
        '直接池化32也明显差于原生784，说明保持通道坐标/较大的幅度仍不足以保住精细控制表示。该对照同时改变空间精度，不能证明任意32-token架构都必然失败。当前也没有单独隔离时间槽选择、空间压缩、幅度和训练范围各自的贡献，不做按RMS比例乘scale的未经验证修复。','',
        '## 当前决定','',
        '不增加v67训练步数，也不启动完整action-head重训。先依据同权重memory替换、完整验证和部署重放定位兼容性；保留该结果，不能把旧dense与新接口差距归因于V-JEPA2对齐目标。下一轮若要修改结构或训练范围，应单独锁定方案和共同基线，再获授权执行训练。','',
        '[全部核对数值](audit_result.json) · [逐窗口memory对照](native_memory_completed.json) · [142窗配对](paired142_validation.csv) · [原始40段动作重放](GPU_completed.json) · [诊断图]('+str(assets/'interface_audit.png')+')']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'completed','parity':allparity,'replay':allreplay,'reproduction':reproduced,'native_memory':summary},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
