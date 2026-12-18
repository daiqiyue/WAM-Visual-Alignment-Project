"""CPU-only complete-result figures and plain-language findings, no new trials."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v14'
HERE=BASE/'evaluation_overlap'
MODES=['native_photometric','native_background_aug','native_background_readout']
NAMES=['Photometric augmentation','Background augmentation','Background + readout alignment']
ZH=['光度增强基线','背景增强基线','背景增强＋读取对齐']
COLORS=['#737b86','#287bb5','#d27830']


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert args.label.replace('_','').replace('-','').isalnum()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    result=read(HERE/'summary.json')
    assert result['status']=='completed_three_policy120_valid_development_rollouts'
    assert result['valid_trials']==120 and result['unique_initial_cases']==40
    assert result['formal_or_reserved'] is False
    for path,expected in result['metadata_sha256'].items():assert sha(path)==expected,path
    training=read(BASE/'training_summary.json');assert training['status']=='completed_all_three_fixed2000_training'
    summary=result['summary'];differences=result['paired_differences']
    table={(r['model'],r['group']):r for r in summary}
    assert len(table)==15
    for mode in MODES:
        for group in ['Clean','OOD','Light','Background','Sensor']:
            row=table[mode,group];assert row['trials']==(30 if group=='OOD' else 10)
            assert row['rate']==row['successes']/row['trials']
    label=BASE/'monitoring'/args.label;label.mkdir(exist_ok=False)
    assets=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])
    figures=assets/'figures/v14_completed_development'/args.label;figures.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.6,4.6));x=np.arange(3);width=.34
    for j,(group,color) in enumerate([('Clean','#4e79a7'),('OOD','#f28e2b')]):
        bars=ax.bar(x+(j-.5)*width,[100*table[mode,group]['rate'] for mode in MODES],width,color=color,label=group)
        for bar in bars:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.2,f'{bar.get_height():.1f}%',ha='center',fontsize=10)
    ax.set_xticks(x,['Photometric\naugmentation','Background\naugmentation','Background +\nreadout alignment'])
    ax.set_ylim(0,108);ax.set_ylabel('Success rate (%)');ax.set_title('Fixed development cases: one training seed')
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.01,1));ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.text(.5,.015,'10 clean + 30 OOD cases per model; exposed subset, not full LIBERO-Plus.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(figures/'clean_OOD_success.png',dpi=180);fig.savefig(figures/'clean_OOD_success.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.2,4.6));x=np.arange(3);width=.24
    for i,(mode,name,color) in enumerate(zip(MODES,NAMES,COLORS)):
        bars=ax.bar(x+(i-1)*width,[100*table[mode,g]['rate'] for g in ['Light','Background','Sensor']],width,label=name,color=color)
        for bar in bars:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.2,f'{bar.get_height():.0f}%',ha='center',fontsize=9)
    ax.set_xticks(x,['Lighting','Background textures','Sensor perturbations']);ax.set_ylim(0,108)
    ax.set_ylabel('Success rate (%)');ax.set_title('OOD development categories: 10 cases each')
    ax.legend(frameon=False,fontsize=9,loc='upper left',bbox_to_anchor=(1.01,1));ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.text(.5,.015,'Same task/initial-state/random-number rules; trajectories can diverge.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(figures/'OOD_categories.png',dpi=180);fig.savefig(figures/'OOD_categories.pdf');plt.close(fig)
    costs=dict(image_cache_GPU_hours=result['allocated_image_cache_GPU_seconds']/3600,
               training_including_unique_smoke_GPU_hours=result['allocated_training_GPU_seconds']/3600,
               control_GPU_hours=result['allocated_control_GPU_seconds']/3600)
    costs['this_run_total_GPU_hours']=sum(costs.values())
    latency=[]
    for mode in MODES:
        status=read(BASE/f'outputs/native_eval2000_attempt0/{mode}/seed0/status.json')
        latency.append(dict(mode=mode,resident_policy_chunk_latency=status.get('neural_chunk_latency_seconds'),
                            parent_PyTorch_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),
                            note='Eight-action replanning chunk; allocator peak excludes renderer/GL and is not full-board memory'))
    retained=read(BASE/'monitoring/actual1000_allarms_checkpoint_coverage.json')
    for checkpoint in retained['checkpoints']:assert sha(checkpoint['path'])==checkpoint['sha256']
    text=['# v14实际完成结果：同状态背景增强与读取对齐','',
          f"核实UTC：{datetime.datetime.now(datetime.timezone.utc).isoformat()}。本页只读取已完成结果，没有新增训练或rollout。",'',
          '这是一个seed、预先固定的40个已暴露开发案例：十个clean，光照/背景/传感器各十个。三个模型均从相同发布C0独立训练2000步；C0先前见过libero_all，我们后训练只使用LIBERO-10。该子集不是完整LIBERO-Plus，也不是新正式测试。','',
          '| 设置 | Clean | OOD整体 | 光照 | 背景 | 传感器 |','|---|---:|---:|---:|---:|---:|']
    for mode,name in zip(MODES,ZH):
        cells=[]
        for group in ['Clean','OOD','Light','Background','Sensor']:
            row=table[mode,group];cells.append(f"{row['successes']}/{row['trials']} ({100*row['rate']:.1f}%)")
        text.append('| '+name+' | '+' | '.join(cells)+' |')
    text+=['','三个对照的含义：第二组减第一组，测量新渲染数据域内背景增强的影响；第三组减第二组，测量同样背景数据上额外读取对齐的影响。第三组与第一组的差别同时包含数据和对齐。旧LeRobot数据域策略只能提供历史背景，不能隔离本轮alignment的因果贡献。','',
           '当前教师不是DINO或Theia。辅助目标是本模型自己在干净观察下的动作交叉注意力输出，停止目标梯度；增强分支学习接近它。保留原动作DiT、八个已有多层残差reader、视频/动作rank8 LoRA与原动作/视频FM目标，权重0/0/0.1、学习率1e-5。没有更换动作头或推理教师。','',
           '| 配对比较 | 组别 | 净变化 | 条件任务bootstrap 95%区间 | 新增成功 | 失去成功 |','|---|---|---:|---|---|---|']
    names=dict(zip(MODES,ZH))
    for row in differences:
        low,high=row['descriptive_task_percentile95_pp']
        text.append(f"| {names[row['control']]} → {names[row['method']]} | {row['group']} | {row['difference_pp']:+.2f}pp | [{low:+.2f}, {high:+.2f}]pp | {', '.join(row['gains']) or '无'} | {', '.join(row['losses']) or '无'} |")
    text+=['','区间只描述这些固定案例、一个训练seed上的任务分组重采样，不包含训练seed变化或未见扰动的不确定性。它不能单独证明普遍显著收益。每个类别均为十条，因此本轮OOD的类别等权平均与30条pooled结果相同。','',
           '所有120条实际case合同、40个共同起点和120组模型间配对均经终审。策略执行后轨迹自然分歧；配对只保证起点与随机数规则。真实520步失败保留，没有重跑以改善成绩。失败语义类型没有人工标注；不把它们自动解释为抓取、识别或规划的因果错误。','',
           '每组实际训练覆盖308独立示范、1987唯一窗口，原308/71 episode划分不变；验证只有固定20窗口/10验证示范。重复窗口和噪声采样不是更多独立示范。完整参数/全部loss恢复、336训练张量/优化器有限性、原生重复推理以及评测加载全部336张量均已验证。六个500/1000中间checkpoint的历史哈希再次通过，未被后续保存改写。','',
           '离线背景动作误差曾更低，但额外对齐的clean误差在2000步比同背景基线高16.51%，光度误差也相对更高。读取MSE的clean目标随模型变化；这些误差不能替代控制成功率。学习曲线保留0/500/1000/2000实际点，没有把插值或未测项目当成测量。','',
           '调度修订只让已完成模型的评测与剩余冻结训练重叠。原等待CPU6888965在提交GPU前取消；每个2000权重与完整CPU证书SHA在该模型首个trial前单独绑定，全部196源、原40案例、RNG与策略函数保持锁定。原协议和修订均保留，没有复制评测以扩大样本。','',
           'GPU开销为Slurm实际分配时间，包含加载、验证和恢复检查，不能当作纯训练kernel时间。三个训练节点吞吐不同，不能用单次墙钟比率断言辅助loss的算法开销。以下只计本轮缓存、训练和控制，不替代整个项目费用，也未掩盖之前独立数据诊断的失败记录。','']
    for key,value in costs.items():text.append(f'- {key}: {value:.4f}')
    text+=['','推理无额外视觉教师。每模型的实际8步动作重规划神经延迟和PyTorch显存峰值保留在本页对应JSON；该峰值不含渲染器/GL，也不是整板显存。','',
           '下一步决定仍需依据全部得失案例与单seed局限作出。本页不自动加训、不筛选中间checkpoint、不启动新seed，也不把达到某个loss或一个开发子集成绩当成总体目标完成。v3final已经暴露，不用于新配置选择；保留测试尚未在本轮运行。','',
           '原始入口：evaluation_overlap/summary.json、by_case.csv、paired_cases.csv、success_rates.csv。所有视频路径在逐案表中；没有编造人类审阅。']
    report=BASE/'completed_findings.md';assert not report.exists();report.write_text('\n'.join(text)+'\n')
    output=dict(status='completed_read_only_v14_report_and_figures',CPU_job=os.environ['SLURM_JOB_ID'],
                source_summary_sha256=sha(HERE/'summary.json'),source_training_summary_sha256=sha(BASE/'training_summary.json'),
                monitoring_source_sha256=sha(__file__),raw_results=summary,paired_differences=differences,
                costs=costs,inference=latency,report=str(report),figures=str(figures),
                retained_intermediate_hashes_unchanged=True,new_GPU_measurements=0,new_policy_rollouts=0,
                general_near_clean_robustness_proven=False,scope='Completed single-seed exposed development evidence only')
    (label/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    (label/'source.py').write_bytes(Path(__file__).read_bytes())
    (BASE/'monitoring/completed_entry.json').write_text(json.dumps(dict(report=str(report),evidence=str(label/'summary.json'),figures=str(figures)),indent=2)+'\n')
    print(json.dumps(dict(report=str(report),evidence=str(label/'summary.json'),figures=str(figures),new_policy_rollouts=0),indent=2),flush=True)


if __name__=='__main__':main()
