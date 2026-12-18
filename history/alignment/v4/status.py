from .common import *
import subprocess,collections,csv

def main():
 verify_v3();jobs_path=BASE/'evidence/jobs.json';jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else [];ids=[r['job_id'] for r in jobs];raw=subprocess.check_output(['sacct','-j',','.join(ids),'-X','-n','-P','--format=JobIDRaw,State,ElapsedRaw,NodeList,AllocTRES'],text=True) if ids else '';observed={};gpu_hours=0
 for line in raw.splitlines():
  p=line.split('|')
  if len(p)<5:continue
  observed[p[0]]={'Slurm_state':p[1],'elapsed_seconds':int(p[2]),'node':p[3]};gpu_hours+=int(p[2])/3600 if 'gres/gpu=1' in p[4] else 0
 for job in jobs:
  if job['job_id'] in observed:
   job.setdefault('submission_state',job.get('state'));job['state']=observed[job['job_id']]['Slurm_state'];job['elapsed_seconds']=observed[job['job_id']]['elapsed_seconds']
 write(jobs_path,jobs)
 (BASE/'evidence/slurm_accounting.txt').write_text(raw);completed=[];failed=[]
 for p in (BASE/'outputs/diagnostics').glob('*/*/status.json'):
  d=json.loads(p.read_text())
  if d['status']=='completed':completed.append(str(p.parent.relative_to(ROOT)))
  elif d['status']=='failed':failed.append({'path':str(p.relative_to(ROOT)),'error':d.get('error')})
 replay_path=BASE/'outputs/replay_pairs/status.json';replay=json.loads(replay_path.read_text()) if replay_path.exists() else {};reviews_path=BASE/'evidence/agent_visual_reviews.json';reviews=json.loads(reviews_path.read_text())['reviews'] if reviews_path.exists() else {}
 mechanism_path=BASE/'mechanism_diagnostics.json';mechanism=json.loads(mechanism_path.read_text()) if mechanism_path.exists() else {};decision_path=BASE/'evidence/correction_decision.json';decision=json.loads(decision_path.read_text()) if decision_path.exists() else {'status':'pending_diagnostics'}
 snapshot={'updated_UTC':utc(),'v3_training_complete':21,'v3_formal_models_complete':22,'v3_valid_episodes':3278,'v3_final_no_rerun':True,'v3_final_exposed_for_v4':True,'GPU_hours_actual':gpu_hours,'GPU_hours_soft_cap':10,'GPU_hours_requested_upper_bound':sum(r['requested_GPU_minutes'] for r in jobs)/60,'Slurm':observed,'same_state_replay':{'status':replay.get('status','not_run'),'completed_pairs':len(replay.get('cases',[])),'valid_pairs':sum(r['valid_same_state_pair'] for r in replay.get('cases',[]))},'completed_model_diagnostics':completed,'failed_model_diagnostics':failed,'fixed_visual_reviews_completed':len(reviews),'fixed_visual_reviews_planned':26,'new_policy_training_started':False,'mechanism_diagnostics_status':mechanism.get('status','not_run'),'correction_decision':decision,'v4_analysis_complete':len(completed)==5 and len(reviews)==26 and mechanism.get('status')=='completed' and decision.get('status')=='skip_new_training' and all(r['Slurm_state']=='COMPLETED' for r in observed.values())}
 write(BASE/'evidence/progress.json',snapshot)
 previous=ROOT/'STATUS.md'
 if previous.exists():
  history=BASE/'evidence/status_history';history.mkdir(exist_ok=True);(history/(utc().replace(':','-')+'.md')).write_text(previous.read_text())
 text=f'''# Execution status — v4 analysis of completed v3

更新时间 UTC {utc()}。v3已经完成21个训练模型、22个策略/参考的3278条正式评测；18/22仅为历史恢复快照。本轮不提交补跑v3 final。v3正式CSV、checkpoint和源码哈希保持不变；它们对任何v4调参均为已暴露数据。

已完成CPU成果整理：alignment/v4/concise_v3_findings.md。完整AGRA discordant列表40对（vs继续16赢5输；vs冻结12赢7输），同seed全部7设置共同背景失败70组；22/30背景变体被全部21个训练模型失败。审阅清单预先固定26例，当前agent-assisted visual reviews {len(reviews)}/26；未审阅项不填人工标签，human confirmation均未完成。

同状态离线重放：{replay.get('status','not_run')}，已有{len(replay.get('cases',[]))}/30配对，其中{sum(r['valid_same_state_pair'] for r in replay.get('cases',[]))}组状态/指令/相机严格匹配；仅复用旧开发集已保存动作，不加载策略、不产生新成功率。模型诊断完成{len(completed)}项，失败{len(failed)}项；实际作业状态见alignment/v4/evidence/progress.json。

本轮GPU实际分配{gpu_hours:.3f}小时，软上限10小时；当前作业预约上限{sum(r['requested_GPU_minutes'] for r in jobs)/60:.3f}小时。策略模型串行加载，GPU计算只在Slurm中。不删除旧结果，不改其他研究作业，不上传文件。

机制诊断汇总：{mechanism.get('status','not_run')}；修正决定：{decision['status']}；本轮分析完成：{snapshot['v4_analysis_complete']}。未启动任何新策略训练。计划：alignment/v4/correction_plan.md。机制结论以实际完成的mechanism_diagnostics.json为准，不将排队脚本视为结果。

交付：alignment/v4/concise_v3_findings.md、paired_case_review.csv、review_gallery/index.html、mechanism_diagnostics.json、v4_analysis_report.md及README.md。最终报告只引用已完成诊断；human confirmation为0，当前/未来目标因果贡献和背景attention机制仍未被证明。
'''
 previous.write_text(text);write(ROOT/'RUN_PLAN_v4.json',snapshot)
 (ROOT/'METHOD_MAPPING_v4.md').write_text('# v4 diagnostic mapping\n\nv3 remains the completed historical comparison. v4 uses existing final videos as exposed diagnostics and old-development fixed-action replay plus episode-disjoint train/validation model probes. No new backbone/action head or combined method.\n\nAGRA: same physical state, instruction and camera geometry; raw action-path post-block8/17, separately current/future and camera; teacher stability and repeat-current references; group-normalized gradient diagnostics.\n\nS-VAM: reuse learned-target validation and previous whole-branch wiring. New interventions alter only selected future-time semantic/geometry outputs, preserve current output/other branch/raw video, and match per-time/view RMS. Online current references are inputs to the decoder, not an independent direct fusion source.\n\nRobust: compare noisy-GT actions and actual sampler inputs at identical action-noise times, raw queries versus head outputs, future absolute/delta targets, within-view time shuffle, and equal-budget episode-disjoint probes. No high-LR retry.\n\nCurrent completion evidence: alignment/v4/evidence/progress.json.\n')
 print(json.dumps(snapshot,indent=2))
if __name__=='__main__':main()
