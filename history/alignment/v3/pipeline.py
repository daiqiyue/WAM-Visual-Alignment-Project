"""Event-driven Slurm CPU finalizer; never reserves a GPU while waiting."""
from .common import *
import argparse,subprocess,traceback
from .formal_aggregate import main as aggregate

def submit_next(phase,dependencies):
 dependencies=sorted(set(str(x) for x in dependencies));assert dependencies
 command=['sbatch','--parsable','--dependency','afterany:'+':'.join(dependencies),'--job-name','v3-chain-'+phase,str(BASE/'pipeline_cpu.sbatch'),phase]
 job=subprocess.check_output(command,text=True).strip()
 with (BASE/'evidence/pipeline_jobs.jsonl').open('a') as out:out.write(json.dumps({'phase':phase,'job_id':job,'afterany':dependencies,'parent_CPU_job':os.environ.get('SLURM_JOB_ID'),'submitted_UTC':utc()})+'\n')
 print('DEPENDENCY_CPU_JOB',phase,job);return job

def states(ids):
 raw=subprocess.check_output(['sacct','-j',','.join(ids),'-X','-n','-P','--format=JobIDRaw,State'],text=True)
 return {p[0]:p[1].split()[0].rstrip('+') for line in raw.splitlines() if len(p:=line.split('|'))>=2}

def attention(reason,details):
 write(BASE/'evidence/pipeline_attention.json',{'updated_UTC':utc(),'reason':reason,'details':details,'no_policy_failures_imputed':True,'next_command':'PYTHONPATH=alignment phase1/envs/models/bin/python -m v3.pipeline '+details.get('phase','training')})
 print('ATTENTION',reason)

def refresh(phase):
 for module in ['v3.formal_progress','v3.report','v3.write_report']:
  subprocess.run([sys.executable,'-m',module],check=True)
 progress=json.loads((BASE/'evidence/formal_progress.json').read_text());trained=progress['newly_completed_models']+progress['reused_models'];final_path=ROOT/'formal_results_v3.json';final=json.loads(final_path.read_text()) if final_path.exists() else None
 status_path=ROOT/'STATUS.md';history=BASE/'evidence/status_history';history.mkdir(exist_ok=True)
 if status_path.exists():(history/(utc().replace(':','-')+'.md')).write_text(status_path.read_text())
 stage='正式训练进行中' if trained<21 else ('正式评测已完整完成' if final and final['all_complete'] else '正式训练完成，最终评测进行中')
 text_value=f'''# Execution status — v3

当前阶段：{stage}。UTC更新时间：{utc()}。Slurm依赖链状态：{phase}。

接口审计/正确性/扩数据单seed均已实际完成。七个设置各5000动作更新，共35000；各使用308训练episodes/4861不同窗口，71旧验证episodes保持独立（142验证窗口）。全部精确下一更新恢复差0。所有旧v1/v2结果、失败记录和源码保留。

current-only指只以当前RGB条件输入；原接口已含392当前+392高斯噪声未来tokens，动作读取全部post-block17 memory。v3修正native像素归一化与timestep精度；三个seed同卡hidden/action max与RMS差0。所有分支独立从原C0；发布C0曾见libero_all。

固定暴露开发评测共240条完成，七设置都选5000步：continued9/10 clean、5/10 Plus；frozen10/10、7/10；S-VAM与同结构对照均10/10、6/10（逐案例相同）；Robust与query对照均10/10、5/10（逐案例相同）；AGRA10/10、7/10。该单seed小子集不足以宣称可信OOD收益。S-VAM decoder独立生成验证学到目标且动作使用其表示；Robust辅助预测头视角/时间区分较弱，高LR只改善四样本拟合而恶化验证/真实采样，正式保持原配置。

正式21模型当前实际训练完成{trained}/21：复用{progress['reused_models']}个全H100 seed0，新增完成{progress['newly_completed_models']}个。{'其余为实际运行/分阶段恢复/排队，不能算完成。' if trained<21 else '全部21模型均已完成5000更新和恢复检查。'}所有正式训练统一H100；三个混合/H200 seed0重新从C0训练，seed1/2独立，S-VAM decoder按100+seed匹配初始化独立训练8000步。

最终每策略/参考149例：50新clean初始化、10暴露配对clean参考、89新Plus变体。训练全完成才允许启动新最终评测；全部22个策略/参考评测完成才写正式汇总。当前完整最终成绩文件：{'已生成 formal_results_v3.json（3278条有效episode）' if final and final['all_complete'] else '尚未生成，未运行成绩保持为空'}。这仅是Long视觉子集，不能称完整LIBERO-Plus。

评测逐trial重置counter/当前参考cache/RNG，逐chunk核验7+j/8+j种子。正式入口四个旧案例运行检查与只读Plus初态记录检查通过，两个实际clean/Plus初态差0。旧Plus没有完整初态日志，旧开发数据不计算clean/OOD配对gap；新正式gap必须实际状态匹配。人工语义失败标签仍pending，自动step-limit作为有效失败保留。

Slurm依赖链使用pace-cpu/ece/coe-ice的一CPU收尾作业，不占GPU等待；资源失败的正式评测最多两次按原权重/协议续跑，完整成功和失败均保留。协议/源码或训练错误需具体诊断，记录在alignment/v3/evidence/pipeline_attention.json，绝不填策略失败。未读取新最终结果来调参。

旧120GB/20GB项目gate已按用户指令取消；实际硬配额300GiB仍检查。GPU仅在Slurm计算节点，不改其他项目/作业，不删除旧结果，不公开上传或记录token。

报告：next_round_report.md。单seed结果：results_v3.csv。正式实际训练：formal_training_progress_v3.csv。资源：resource_usage_v3.csv。完整最终表仅在完成后生成formal_*_v3.csv。固定运动预测对照：alignment/v3/outputs/motion_comparison/（全部10任务案例，原生短窗口，失败保留）。
'''
 status_path.write_text(text_value)
 repair=BASE/'evidence/asset_repair_resolution.json'
 if repair.exists():
  resolution=json.loads(repair.read_text());status_path.write_text(text_value+'\n资源故障及修复：首次22个正式作业完成1320条clean后因首个Plus官方场景文件缺失而停止。原错误完整保留；已按锁定资源版本补齐62种场景/191依赖，89个OOD场景全部通过Slurm初始化和双相机渲染检查（作业'+str(resolution['preflight_job_id'])+'）。原代码/权重/清单不变，以显式resume保留clean、补跑OOD。clean独立完整统计见formal_clean_only_statistics_v3.csv；该表不代表完整正式结果或OOD收益。\n')
 renderer=BASE/'evidence/renderer_recovery.json'
 if renderer.exists():
  recovery=json.loads(renderer.read_text())
  with status_path.open('a') as stream:stream.write('\n渲染退出恢复记录：'+recovery['created_UTC']+'时已有18/22完整评测、2926/3278有效episode（clean1320、OOD1606），剩余352。4个退出均发生于compute-node的物理GPU4，表现为renderer EOF及清理BrokenPipe，无Slurm OOM标志；底层原因未确认。已保留全部有效结果及原错误，并排除该节点、按相同H100/权重/源码/案例续跑4个作业。此为恢复时快照，最新进度见formal_results_progress.json；不将硬件相关性当作已证明根因。\n')
 audit=BASE/'evidence/formal_final_integrity.json'
 if final and final['all_complete'] and audit.exists():
  checked=json.loads(audit.read_text());assert checked['status']=='passed'
  with status_path.open('a') as stream:stream.write('\n最终独立复核通过：3278条episode、136405个动作chunk，1320条修复前clean逐文件字节一致，源码及checkpoint SHA匹配。三seed正式结果已汇总；S-VAM对同结构对照OOD宏平均+1.85pp（条件95%区间跨0），Robust对query对照-2.22pp（跨0），AGRA对继续基线+4.07pp（[+1.11,+7.41]pp），对冻结基线+1.85pp（跨0）。AGRA为有限、跨seed一致的正向信号；事后补充任务检验p=0.0625、六组Holm p=0.375，不将其写成已确认普遍收益。预定分析保持不变；事后分析有明确标记。详情：formal_credibility_checks_v3.csv、next_round_report.md。人工语义失败标签仍未完成。\n')
 import yaml
 plan_path=ROOT/'RUN_PLAN_v3.yaml';plan=yaml.safe_load(plan_path.read_text());plan['execution_status']['formal']=f'actual completed{trained}/21, reused{progress["reused_models"]}, new complete{progress["newly_completed_models"]}; latest phase{phase}';plan['execution_status']['final']='all22 completed149cases each,3278valid episodes' if final and final['all_complete'] else 'not complete; unrun scores empty';plan['evaluation']['final_has_been_run']=bool(final and final['all_complete']);plan_path.write_text(yaml.safe_dump(plan,sort_keys=False,allow_unicode=True))
 mapping=ROOT/'METHOD_MAPPING_v3.md';text_mapping=mapping.read_text().split('\n<!-- execution-phase -->')[0];mapping.write_text(text_mapping+f'\n<!-- execution-phase -->\n\nActual phase UTC{utc()}: {phase}; formal models completed{trained}/21, final full results {bool(final and final["all_complete"])}. Mechanism definitions and locked model sources unchanged. Actual tables: formal_training_progress_v3.csv and completed-only formal_*_v3.csv.\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['training','evaluation']);args=p.parse_args()
 try:
  if args.phase=='training':
   subprocess.run([sys.executable,'-m','v3.complete_formal_training','--submit-evaluation'],check=True)
   registry=BASE/'evidence/formal_evaluation_submissions.json'
   if registry.exists():
    jobs=json.loads(registry.read_text());assert len(jobs)==22;submit_next('evaluation',[r['job_id'] for r in jobs.values()]);refresh('formal_evaluation_submitted');return
   jobs=json.loads((BASE/'evidence/formal_submissions.json').read_text());latest={k:r['job_id'] for k,r in jobs.items() if not k.startswith('decoder_')}
   chain=BASE/'evidence/formal_staged_jobs.jsonl'
   if chain.exists():
    for line in chain.read_text().splitlines():
     r=json.loads(line);latest[r['mode']+'_seed'+str(r['seed'])]=r['job_id']
   observed=states(list(latest.values()));live={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'}
   active=[job for job in latest.values() if observed.get(job) in live]
   failures={key:observed.get(job,'UNKNOWN') for key,job in latest.items() if observed.get(job) not in live|{'COMPLETED'}}
   if failures:attention('Formal training has an actual failed/unknown tail; preserve checkpoints/logs for diagnosis',{'phase':'training','jobs':failures});refresh('training_requires_diagnosis');return
   if not active:attention('No live formal training tail but21 completion gate not satisfied',{'phase':'training','tails':latest});refresh('training_requires_diagnosis');return
   submit_next('training',active);refresh('formal_training_running');return
  if aggregate():
   refresh('formal_evaluation_complete');write(BASE/'evidence/pipeline_complete.json',{'completed_UTC':utc(),'formal_results':'formal_results_v3.json','final_policy_runs':22,'valid_episodes':3278,'human_semantic_failure_labels':'pending'});return
  registry=BASE/'evidence/formal_evaluation_submissions.json';jobs=json.loads(registry.read_text());observed=states([r['job_id'] for r in jobs.values()]);waiting=[];needs_attention={}
  for key,row in jobs.items():
   label,seed=key.rsplit('_seed',1);path=BASE/'outputs/formal_evaluation'/label/f'seed{seed}/attempt0/status.json';d=json.loads(path.read_text()) if path.exists() else {}
   if d.get('status')=='completed' and len(d.get('results',[]))==149:continue
   state=observed.get(row['job_id'],'UNKNOWN')
   if state in {'PENDING','RUNNING','CONFIGURING','COMPLETING'}:waiting.append(row['job_id']);continue
   # Retry only resource failures; never overwrite valid policy outcomes or
   # automatically undo user cancellation, change weights, or patch protocol.
   if state in {'NODE_FAIL','TIMEOUT','PREEMPTED'} and len(row.get('retry_history',[]))<2:
    command=row['command'].copy()
    if '--resume' not in command:command.append('--resume')
    job=subprocess.check_output(command,text=True).strip();history=row.get('retry_history',[])+[{'job_id':row['job_id'],'Slurm_state':state,'recorded_cases_preserved':len(d.get('results',[]))}];jobs[key]={**row,'job_id':job,'command':command,'retry_history':history};write(registry,jobs);waiting.append(job)
   else:needs_attention[key]={'Slurm_state':state,'status':d.get('status'),'error':d.get('error'),'recorded_cases':len(d.get('results',[]))}
  if needs_attention:attention('Final evaluation requires concrete infrastructure/protocol diagnosis',{'phase':'evaluation','jobs':needs_attention});refresh('evaluation_requires_diagnosis');return
  if waiting:submit_next('evaluation',waiting);refresh('formal_evaluation_running')
 except Exception:
  attention('Dependency finalizer error',{'phase':args.phase,'error':traceback.format_exc()});raise
if __name__=='__main__':main()
