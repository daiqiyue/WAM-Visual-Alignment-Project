from .common import *
import subprocess
from zoneinfo import ZoneInfo
def main():
 verify();jobs=json.loads((BASE/'evidence/jobs.json').read_text());raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(r['job_id'] for r in jobs),'--format=JobIDRaw,State,ElapsedRaw,NodeList,AllocTRES'],text=True);observed={};cost=0
 for line in raw.splitlines():
  xs=line.split('|')
  if len(xs)<5:continue
  observed[xs[0]]={'state':xs[1],'elapsed_seconds':int(xs[2]),'node':xs[3]};cost+=int(xs[2])/3600 if 'gres/gpu=1' in xs[4] else 0
 (BASE/'evidence/slurm_accounting.txt').write_text(raw);models={}
 for mode in ['svam_cosmos','svam_structure_control']:
  p=BASE/'outputs/closedloop'/mode/'status.json';d=json.loads(p.read_text()) if p.exists() else {};complete=list((BASE/'outputs/closedloop'/mode).glob('*/*/*/metadata.json'));valid=[]
  for p in complete:
   x=json.loads(p.read_text())
   if x.get('status')=='completed' and x.get('v5_contract'):valid.append(p)
  models[mode]={'status':d.get('status','planned'),'valid_completed_trials':len(valid),'planned_trials':60,'job_id':d.get('job_id'),'error':d.get('error')}
 summary_path=BASE/'closedloop_summary.json';summary=json.loads(summary_path.read_text()) if summary_path.exists() else {};done=sum(x['valid_completed_trials'] for x in models.values());snap={'updated_UTC':utc(),'updated_America_New_York':datetime.now(ZoneInfo('America/New_York')).isoformat(),'v3_valid_trials_preserved':3278,'v4_preserved':True,'new_training_updates':0,'GPU_hours_allocated':cost,'GPU_hour_cap':5,'new_rollout_completed':done,'new_rollout_planned':120,'Slurm':observed,'models':models,'learning_progress':'completed' if (BASE/'learning_progress.md').exists() else 'running','closedloop_analysis':summary.get('status','not_run'),'final_v5_complete':done==120 and summary.get('status')=='completed'};write(BASE/'evidence/progress.json',snap);write(BASE/'RUN_PLAN_v5.json',snap)
 text=f'''# Cosmos visual alignment — v5 status

更新时间 {snap['updated_America_New_York']} (America/New_York)。v3的21个训练模型、22个策略/参考、3278条正式评测保持完成和不变；v4诊断保留。新一轮不补跑final、不新增训练。

v5学习曲线整理：{snap['learning_progress']}。实际8000次optimizer更新，两蒸馏分支同时训练，batch1、常数LR1e-4。6000→8000的验证MSE继续改善，不能称已平台化；详见alignment/v5/learning_progress.md。

S-VAM闭环消融：{done}/120条有效完成；不是正式测试。原旧开发集每任务clean1例及OOD1例，共20例；两模型×三条件，起始状态/观察、counter/cache/RNG均配对检查。模型状态：{json.dumps(models,ensure_ascii=False)}。

本轮实际分配GPU {cost:.4f}小时，上限5小时；只在Slurm中计算。作业状态见alignment/v5/evidence/progress.json。计时复核记录保留于budget_after_fixed_smoke.json；不根据新成功率改变案例清单。排队和运行均不计为完成。

入口：alignment/v5/README.md。交付：learning_progress.md、method_fidelity.md、svam_closedloop_ablation.csv、v5_findings.md、course_report_draft.md。闭环汇总当前：{summary.get('status','not_run')}；本轮完整完成：{snap['final_v5_complete']}。无续蒸馏或额外动作训练被自动启动。
'''
 (ROOT/'STATUS.md').write_text(text);print(json.dumps(snap,indent=2))
if __name__=='__main__':main()
