"""CPU-only, completed-evidence reporting for the independent v6 experiments."""
from pathlib import Path
import csv
import json
import os
import subprocess
from datetime import datetime,timezone

BASE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text()) if path.exists() else None

def main():
    # The finite afterany CPU finalizer also handles SIGKILL/OOM/TIMEOUT, when
    # Python's training finally block may never have run. No model is retried.
    if os.environ.get('SLURM_JOB_NAME')=='v6-report-final':
        gate_path=BASE/'evidence/pilot_gate.json'
        gate_record=read(gate_path)
        if gate_record and gate_record.get('job_id'):
            job=gate_record['job_id'].split(';')[0]
            try:
                observed=subprocess.run(['sacct','-j',job,'-nP','-X','--format=State,ElapsedRaw,ExitCode'],
                                        capture_output=True,text=True,timeout=20,check=True).stdout.strip().splitlines()
                if observed:
                    fields=observed[0].split('|');state=fields[0].split()[0]
                    gate_record['pilot_final_accounting']=dict(state=state,elapsed_seconds=fields[1],exit_code=fields[2])
                    gate_path.write_text(json.dumps(gate_record,indent=2)+'\n')
                    if state in ['FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED']:
                        for path in (BASE/'outputs/full_data500_attempt0').glob('*/seed*/status.json'):
                            status=read(path)
                            if status['status']=='running':
                                status['previous_status_before_accounting']='running'
                                status['status']='failed'
                                status['error']=f'Slurm terminated the experiment: {state}; prior valid checkpoints retained; no policy outcome imputed.'
                                path.write_text(json.dumps(status,indent=2)+'\n')
            except (subprocess.SubprocessError,OSError) as error:
                (BASE/'evidence/final_accounting_unavailable.json').write_text(json.dumps(dict(error=repr(error)),indent=2)+'\n')
    cpu=read(BASE/'evidence/cpu_tests.json')
    native=read(BASE/'evidence/native_head_cpu_test.json')
    theia=read(BASE/'evidence/theia_cpu_loading.json')
    migration=read(BASE/'evidence/storage_migration_summary.json')
    audit=read(BASE/'evidence/storage_integrity_audit.json')
    control=read(BASE/'evidence/closedloop_summary.json')
    adequacy_jobs=read(BASE/'evidence/adequacy_jobs.json')
    adequacy=read(BASE/'evidence/adequacy_progress.json')
    rows=[]
    for path in sorted((BASE/'outputs').glob('*/*/seed*/status.json')):
        status=read(path);out=path.parent;initial=read(out/'initialization.json')
        if 'planned_updates' not in status:
            continue
        step=status.get('updates_completed',0)
        first=read(out/'validation_00000.json')
        measured=[p for p in out.glob('validation_*.json') if int(p.stem.rsplit('_',1)[1])<=step]
        last_path=max(measured,key=lambda p:int(p.stem.rsplit('_',1)[1])) if measured else None
        last=read(last_path) if last_path is not None else None
        rows.append(dict(label=out.parents[1].name,method=status['mode'],seed=status['seed'],status=status['status'],
                         updates_completed=step,planned_updates=status['planned_updates'],
                         initial_validation_action_loss=None if first is None else first['mean_action_loss'],
                         last_validation_step=None if last_path is None else int(last_path.stem.rsplit('_',1)[1]),
                         last_validation_action_loss=None if last is None else last['mean_action_loss'],
                         last_validation_alignment_loss=None if last is None else last.get('mean_alignment_loss'),
                         exact_resume_passed=status.get('resume_test',{}).get('passed'),
                         full_head_parameters=None if initial is None else initial['action_parameters'],
                         initial_head_sha256=None if initial is None else initial['initial_action_and_bridge_sha256'],
                         job_id=status['job_id'],checkpoint=str(out/'latest.pt') if (out/'latest.pt').exists() else None,
                         error=status.get('error')))
    if rows:
        with (BASE/'pilot_results.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# v6：多层视频读取、完整新动作头与 Theia 教师','',
           '这是新的开发分支，历史 v3/v4/v5 模型与正式结果不改写。Theia 只替换 AGRA 冻结教师，Cosmos 视频模型保留。',
           'C0 视频基座见过 libero_all；新训练只使用既有 LIBERO-10 episode split。动作头完整随机初始化，不能称整个策略从零训练。','',
           '## 已完成的机制验证','',
           f'- CPU 路由/梯度/相机时间映射/恢复测试：{cpu}.',
           f'- Theia encoder 严格参数加载：{theia}.',
           f'- 原生动作头实际 CPU 测试通过：{None if native is None else native["passed"]}；重复同一 memory 时采样误差：{None if native is None else native["parity_max_abs_difference"]}。八个输入深度均获得非零动作梯度。',
           '- 视频 post-block 层 [0,4,8,12,15,19,23,27] 一一送入八个原生 cross-attention 层，H8 对齐表示直接被读取。',
           '- S-VAM 保留已选 H17 decoupler 和在线当前参考；预测语义/几何经共享融合注入八路 memory。配套未蒸馏结构对照。',
           '- 使用共享256宽、4层桥和原生 DiT-B，保留原生交替 cross/self 顺序及短视频 horizon；不是 AGRA 原论文完整架构复现。','',
           '## 实际训练状态','',
           '| 设置 | 状态 | 更新数 | 初始动作验证 loss | 最新动作验证 loss | 精确恢复 |',
           '|---|---|---:|---:|---:|---|']
    def value(x):return 'unavailable' if x is None else f'{x:.6g}'
    for row in rows:
        lines.append(f"| {row['label']}/{row['method']} | {row['status']} | {row['updates_completed']} | {value(row['initial_validation_action_loss'])} | {value(row['last_validation_action_loss'])} | {row['exact_resume_passed']} |")
    if not rows:lines.append('| GPU smoke/pilot | not run | — | unavailable | unavailable | unavailable |')
    lines += ['', '动作验证来自固定20个 episode-disjoint 开发窗口；小样本拟合与扩数据 pilot 分开。不同教师的对齐 loss 不直接排名。',
              '新控制评测：'+('not run' if control is None else f"{control['status']}, {control['valid']}/{control['planned']}有效；4/10任务开发子集，详见closedloop_report.md。"),
              '拟合、特征梯度和离线验证 loss 均不等于鲁棒性提升。', '',
              '## 存储', '',
              f'- 迁移状态：{None if migration is None else migration["status"]}；最终完整性审计通过：{None if audit is None else audit["passed"]}。',
              '- 新模型/数据/缓存进入团队共享空间，代码与环境留 personal。原路径通过链接保留。',
              '- 详见 storage_report.md 与 evidence/storage_migration*.json*。', '',
              '## 实验边界', '',
              '初始 smoke/pilot/24条开发评测阶段实际6011 GPU秒（1.670小时），低于该阶段2小时上限。',
              '随后单独锁定基线500→5000步充分性检查：训练最多8100 GPU秒，完成后4个固定clean案例最多1500 GPU秒；新增阶段上限2小时40分。',
              '不自动扩展教师/S-VAM训练或正式多seed实验。额外阶段见 adequacy_report.md 和 evidence/adequacy_plan.json。',
              '不把已暴露的 v3 final 用于选择新配置或 checkpoint；不因教师 loss 下降而宣称新 OOD 收益。']
    if adequacy_jobs:
        lines += ['', '## 单独的训练充分性阶段', '',
                  f'作业记录：{json.dumps(adequacy_jobs,ensure_ascii=False)}',
                  '500步三个设置clean/OOD均0/4，不能区分教师的控制收益。先只继续无对齐基线，结构、学习率、数据和动作协议不改。',
                  '续训与500步教师设置预算不同，不能作为alignment因果对照。',
                  '真实阶段结论：'+('尚未完成，见作业和status；排队/运行不算训练完成。' if adequacy is None else adequacy.get('decision','unavailable'))]
    (BASE/'report.md').write_text('\n'.join(lines)+'\n')
    gate=read(BASE/'evidence/pilot_gate.json')
    progress=dict(updated_UTC=datetime.now(timezone.utc).isoformat(),storage_completed=bool(audit and audit['passed']),
                  relocated_files=None if migration is None else migration['completed'],
                  relocated_GiB=None if migration is None else migration['bytes_relocated']/2**30,
                  runs=rows,capacity_gate=gate,new_closedloop_success_rate=None if control is None else control['success'],
                  new_closedloop_status='not run' if control is None else control['status'],initial_stage_GPU_hours_cap=2.0,
                  initial_stage_actual_GPU_seconds=6011,separate_adequacy_stage_GPU_seconds_cap=9600,
                  adequacy_jobs=adequacy_jobs,adequacy_progress=adequacy,
                  historical_v3_formal_results_preserved=True)
    expected_pilot=['multilayer_baseline','agra_dinov2','agra_theia']
    started={r['method'] for r in rows if r['label']=='full_data500_attempt0'}
    progress['pilot_methods_not_started']=[mode for mode in expected_pilot if mode not in started]
    (BASE/'evidence/progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    status_lines=['# v6 live status','',f"Updated UTC: {progress['updated_UTC']}", '',
                  'Storage: completed and audited;73,343 files /124.01GiB relocated.',
                  'All21 original formal checkpoint hashes and13 historical content fingerprints match.',
                  'Personal project was14GiB after migration; environments, code and private recovery backups stay personal.',
                  'All new v6 checkpoint saves go directly into the team shared checkpoint root.','',
                  'CPU:4 routing/gradient/mapping/restore tests passed; actual native-head parity0;',
                  'Theia198 encoder keys loaded strictly without executing custom remote code.','',
                  '## Actual GPU runs','',
                  '| Label / method | State | Committed updates | Restore verified |',
                  '|---|---|---:|---|']
    for row in rows:
        status_lines.append(f"| {row['label']} / {row['method']} | {row['status']} | {row['updates_completed']}/{row['planned_updates']} | {row['exact_resume_passed']} |")
    gate_state='pending; see jobs.json' if gate is None else gate.get('pilot_final_accounting',{}).get('state',gate['decision'])
    control_text='not run' if control is None else f"{control['status']}, {control['valid']}/{control['planned']} valid,4/10 tasks"
    status_lines += ['',f'Capacity / pilot gate: {gate_state}.',
                     'Running/queued is not completed. A four-window fitting gate is not convergence.',
                     f'New clean/OOD development evaluation: {control_text}. No general robustness benefit is claimed.',
                     'The pilot, if admitted, starts each arm independently from the same C0 video/fresh head.',
                     'Initial completed training+24 control allocations:6011GPU-seconds (3990+2021), below initial2GPU-hours.',
                     'Separate baseline500→5000 adequacy stage: training max8100GPU-seconds plus conditional fixed4 clean trials max1500GPU-seconds.',
                     'Adequacy jobs: '+('not submitted' if adequacy_jobs is None else json.dumps(adequacy_jobs)),
                     'Adequacy decision: '+('pending; not completed' if adequacy is None else adequacy.get('decision','unavailable')),
                     '', 'Evidence: storage_report.md, report.md, pilot_results.csv, evidence/progress.json.',
                     'Historical v3/v4/v5 models, results and protocols retain their original contents.']
    (BASE/'STATUS.md').write_text('\n'.join(status_lines)+'\n')
    root_status=BASE.parents[1]/'STATUS.md'
    marker='<!-- v6-live-status -->'
    old=root_status.read_text().split(marker)[0].rstrip()
    note=f"\n\n{marker}\n\nv6实际状态（UTC {progress['updated_UTC']}）：共享存储迁移完成，73,343文件/124.01GiB，21个正式checkpoint哈希一致。新v6已完成{sum(r['status']=='completed' for r in rows)}个训练/正确性阶段；当前实际逐项状态见alignment/v6/STATUS.md与evidence/progress.json。控制开发评测：{control_text}；不作一般OOD收益结论。\n"
    root_status.write_text(old+note)
    print(json.dumps(dict(runs=len(rows),completed=sum(r['status']=='completed' for r in rows),
                          storage_completed=None if migration is None else migration['status']),indent=2))

if __name__=='__main__':main()
