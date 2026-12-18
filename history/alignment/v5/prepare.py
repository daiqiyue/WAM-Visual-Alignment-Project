from .common import *
import statistics,shutil
def main():
 assert not (BASE/'plan.json').exists(),'Preserve fixed v5 plan'
 (BASE/'evidence').mkdir(parents=True,exist_ok=True)
 shutil.copy2(ROOT/'STATUS.md',BASE/'evidence/STATUS_before_v5.md')
 v4=json.loads((ROOT/'alignment/v4/plan.json').read_text());preserved=dict(v4['immutable_v3_sha256'])
 for name in ['next_round_report.md','METHOD_MAPPING_v3.md','METHOD_MAPPING_v4.md','alignment/src/svam.py','alignment/v4/mechanism_diagnostics.json','alignment/v4/v4_analysis_report.md','alignment/v4/concise_v3_findings.md','alignment/v4/paired_case_review.csv','alignment/v4/outputs/diagnostics/svam_cosmos/6633784/result.json']:
  preserved[name]=sha(ROOT/name)
 for p in (ROOT/'alignment/v3/outputs/distillation').glob('seed*/*'):
  if p.is_file() and p.suffix in ['.json','.jsonl']:preserved[str(p.relative_to(ROOT))]=sha(p)
 dev=json.loads((ROOT/'development_protocol_v3.json').read_text());cases=[]
 for task,c in enumerate(dev['clean']):
  plus=[x for x in dev['plus'] if x['base_task_name']==c['base_task_name']];assert len(plus)==3
  # Preserve the old development evaluator's category rotation, independent of outcomes.
  selected=plus[task%3]
  for suite,spec in [('clean',c),('plus',selected)]:cases.append({'case_id':f'task{task:02d}_{suite}','task_index':task,'suite':suite,'spec':spec})
 assert len(cases)==20 and len({c['spec']['base_task_name'] for c in cases})==10
 gate=json.loads((ROOT/'formal_training_complete_v3.json').read_text());models=[r for r in gate['models'] if r['mode'] in ['svam_cosmos','svam_structure_control'] and r['training_seed']==0];assert len(models)==2
 timings=[]
 for mode in ['svam_cosmos','svam_structure_control']:
  status=json.loads((ROOT/f'alignment/v3/outputs/evaluation/{mode}/step5000/status.json').read_text());ratios=[r.get('seconds',r.get('elapsed_seconds'))/r['steps'] for r in status['results']];timings.append({'mode':mode,'historical_hardware':status['GPU'],'count':len(ratios),'max_wall_seconds_per_policy_step':max(ratios),'median_wall_seconds_per_policy_step':statistics.median(ratios),'source_checkpoint_not_necessarily_v5_locked_checkpoint':True})
 cap=max(t['max_wall_seconds_per_policy_step'] for t in timings)*520*120/3600
 plan={'created_UTC':utc(),'role':'v5 exposed old-development only; no new training or final evaluation','preserved_sha256':preserved,'models':models,'conditions':['native','repeat_predicted_current','reverse_future_time'],'cases':cases,'selection_rule':'one clean init0 per old-development task; one Plus case selected by task_index%3 among that task old-development ordered three categories, identical to old evaluator selection; no outcomes read for selection','max_new_rollouts':120,'policy_seed':7,'RNG_rule':'trial reset7; video seed7+chunk, action seed8+chunk; no RNG in interventions','intervention':'both predicted semantic and geometry future T1..4 only, view preserved, T0/raw video/online current references unchanged; per time/view RMS matching exactly v4','hardware':'H100 one GPU per Slurm job, same for both models','GPU_hour_cap':5,'historical_timing':timings,'conservative_120_full_horizon_GPU_hours_excluding_setup':cap,'budget_check':'first fixed clean case three conditions is included in120; inspect timing only; projection at520 steps plus0.3h setup. If projection exceeds4.5GPUh, uniformly revise protocol before viewing new outcomes. Never choose by success.','checkpoint_supplement':'No new GPU checkpoint evaluation unless a critical curve is actually missing; freeze checkpoint list and metrics before running. Existing curves are first priority.','small_residual_diagnostic':'Inspect original fusion source/checkpoint output norms on CPU; collect one bounded raw/residual tensor pair per model from an already-scheduled native action forward, no extra model forward or precision change. Compare actual FP32 add then native BF16 action cast.','source_lock':'lock new runner immediately before first job; all resume signatures must match','learning_tail_description':'show every raw point; summarize fixed6000->8000 relative validation MSE/cosine change plus4000->8000; preserve per-case direction and episode grouping, no convergence inferred from step count alone'}
 plan['identity_sha256']=digest(plan);write(BASE/'plan.json',plan);write(BASE/'evidence/jobs.json',[])
 print(json.dumps({'cases':20,'rollouts':120,'old_timing_full_horizon_GPU_hours':cap,'plan_hash':plan['identity_sha256']},indent=2))
if __name__=='__main__':main()
