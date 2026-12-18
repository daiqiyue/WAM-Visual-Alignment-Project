from .common import *
import csv,collections,shutil
from v3.report import csv_write

def main():
 assert not (BASE/'plan.json').exists(),'Do not silently replace the fixed v4 plan'
 (BASE/'evidence').mkdir(parents=True,exist_ok=True)
 for name in ['next_round_report.md','STATUS.md','METHOD_MAPPING_v3.md']:
  shutil.copy2(ROOT/name,BASE/'evidence'/('v3_'+name))
 final=json.loads((ROOT/'formal_results_v3.json').read_text());assert final['all_complete'] and final['completed_valid_episodes']==3278
 names=['formal_results_v3.json','formal_by_case_v3.csv','formal_by_seed_v3.csv','formal_seed_statistics_v3.csv','formal_paired_differences_v3.csv','formal_credibility_checks_v3.csv','formal_config_v3.json','formal_evaluator_lock_v3.json','final_protocol_v3.json','dataset_split_v3.json','development_protocol_v3.json','alignment/v3/evidence/formal_final_integrity.json']
 for lock in ['formal_config_v3.json','formal_evaluator_lock_v3.json']:names += ['alignment/v3/'+n for n in json.loads((ROOT/lock).read_text())['source_sha256']]
 hashes={n:sha(ROOT/n) for n in sorted(set(names))}
 raw=list(csv.DictReader((ROOT/'formal_by_case_v3.csv').open()));index={(r['method'],r['training_seed'],r['split'],r['base_task_name'],r['variant']):r for r in raw};methods=json.loads((ROOT/'formal_config_v3.json').read_text())['methods'];protocol=json.loads((ROOT/'final_protocol_v3.json').read_text());vid_index={str(r['id']):i for i,r in enumerate(protocol['plus'])}
 def video(method,seed,variant):return str((V3/'outputs/formal_evaluation'/method/f'seed{seed}/attempt0/plus'/f'case{vid_index[variant]:03d}/simulator_rollout.mp4').relative_to(ROOT))
 discordant=[]
 for baseline in ['continued_baseline','frozen_video_baseline']:
  for r in raw:
   if r['method']!='agra_cosmos' or r['split']!='plus':continue
   b=index[baseline,r['training_seed'],'plus',r['base_task_name'],r['variant']]
   if r['success']==b['success']:continue
   discordant.append({'review_id':f"{baseline}_s{r['training_seed']}_v{r['variant']}",'review_kind':'discordant','baseline':baseline,'training_seed':r['training_seed'],'variant':r['variant'],'base_task_name':r['base_task_name'],'category':r['category'],'AGRA_success':int(r['success']),'baseline_success':int(b['success']),'direction':'AGRA_win' if r['success']=='1' else 'AGRA_loss','AGRA_video':video('agra_cosmos',r['training_seed'],r['variant']),'baseline_video':video(baseline,r['training_seed'],r['variant'])})
 selected=[]
 for baseline in ['continued_baseline','frozen_video_baseline']:
  pool=[r for r in discordant if r['baseline']==baseline];strata=collections.defaultdict(list)
  for r in pool:strata[r['category'],r['direction']].append(r)
  for values in strata.values():values.sort(key=lambda r:digest(['v4_review_fixed',r['review_id']]))
  chosen=[]
  while len(chosen)<8 and any(strata.values()):
   for key in sorted(strata):
    if strata[key] and len(chosen)<8:chosen.append(strata[key].pop(0))
  selected+=chosen
 common=[]
 for r in raw:
  if r['method']=='agra_cosmos' and r['split']=='plus' and r['category']=='Background Textures' and all(index[m,r['training_seed'],'plus',r['base_task_name'],r['variant']]['success']=='0' for m in methods):
   common.append({'review_id':f"common_s{r['training_seed']}_v{r['variant']}",'review_kind':'common_background_failure','baseline':'continued_baseline','training_seed':r['training_seed'],'variant':r['variant'],'base_task_name':r['base_task_name'],'category':r['category'],'AGRA_success':0,'baseline_success':0,'direction':'all7_fail','AGRA_video':video('agra_cosmos',r['training_seed'],r['variant']),'baseline_video':video('continued_baseline',r['training_seed'],r['variant'])})
 for task in sorted({r['base_task_name'] for r in common}):selected.append(min([r for r in common if r['base_task_name']==task],key=lambda r:digest(['v4_common_review_fixed',r['review_id']])))
 selected_ids={r['review_id'] for r in selected};rows=[]
 for r in discordant+common:rows.append({**r,'selected_for_visual_review':r['review_id'] in selected_ids,'review_source':'pending' if r['review_id'] in selected_ids else 'not_selected_by_fixed_cap','first_sampled_behavior_difference':'uncertain','sampled_step_interval':'','observation':'','visibility_change':'uncertain','human_confirmation':'not_done'})
 csv_write(BASE/'paired_case_review.csv',rows);csv_write(BASE/'all_discordant_cases.csv',discordant);csv_write(BASE/'all_common_background_failures.csv',common)
 data=json.loads((ROOT/'dataset_split_v3.json').read_text());probe=[]
 for split,n in [('train',2),('validation',1)]:
  for task in range(10):
   episodes=sorted([e for e in data['episodes'] if e['split']==split and e['task_index']==task and e['length']>=20],key=lambda e:digest(['v4_probe_episode',e['episode_index']]))[:n]
   for e in episodes:
    for fraction in [.25,.75]:probe.append({'split':split,'task_index':task,'episode_index':e['episode_index'],'frame':int((e['length']-9)*fraction)})
 dev=json.loads((ROOT/'development_protocol_v3.json').read_text());pairs=[]
 for task,c in enumerate(dev['clean']):
  clean_folder=V3/'outputs/evaluation/frozen_video_baseline/C0_reference/clean'/f'case{task:03d}';meta=json.loads((clean_folder/'metadata.json').read_text());offset=0 if task%2==0 else min(128,meta['steps']-9)
  for p in dev['plus']:
   if p['base_task_name']==c['base_task_name']:pairs.append({'pair_id':f"task{task}_{p['category'].split()[0]}",'task_index':task,'clean':c,'plus':p,'replay_start_step':offset,'source_executed_actions':str((clean_folder/'actions.npy').relative_to(ROOT)),'protocol':'old exposed development only; fixed C0 action replay, no policy rollout'})
 plan={'created_UTC':utc(),'source_instruction_sha256':sha(ROOT/'Codex_Cosmos25_v4_After_Completed_Evaluation.md'),'immutable_v3_sha256':hashes,'v3_final_complete':True,'v3_final_now_exposed_for_v4':True,'never_submit_v3_final':True,'GPU_hour_soft_cap':10,'planned_diagnostic_wall_hour_upper_bound':5.0,'one_policy_loaded_at_a_time':True,'case_review':{'all_discordant':len(discordant),'all_common_background_failure_seed_variants':len(common),'selected_cases':selected,'selection':'8 per comparison, category/direction round-robin; one deterministic hash-min common failure per task; fixed before reading videos','sample_steps':[0,8,32,64,128,192,256,384,'last'],'review_is_agent_assisted_not_human':True},'paired_render_replay':pairs,'probe_windows':probe,'AGRA_validation_samples':20,'SVAM_validation_samples':20,'Robust_probe_train_episodes':20,'Robust_probe_validation_episodes':10,'action_noise_times':[1,.75,.5,.25],'fixed_noise_seed_base':9100,'correction':'not authorized by evidence yet; decide after measured diagnostics; at most one bounded ablation','future_cache':'bounded query/readout samples only; no whole-dataset multi-layer hidden cache'}
 frozen(BASE/'plan.json',plan)
 write(BASE/'mechanism_diagnostics.json',{'stage':'planned_not_run','v3_results_complete':True,'new_GPU_jobs':[],'new_policy_training_started':False,'v3_teacher_learning_and_wiring_evidence_reused':True,'unknowns':['AGRA invariance vs future contribution','background failure visual stage','S-VAM future-only fusion reliance','raw Robust query vs head vs conditioning distribution']})
 (BASE/'correction_plan.md').write_text('# v4 correction decision — pending diagnostics\n\nNo new policy training is started. One candidate is agra_observed_target_only, preserving both video time groups and complete action memory, but its prerequisite evidence is not yet available. Decide once fixed diagnostics finish; do not change teachers/layers/head/LR/loss together.\n')
 print('Fixed v4 plan:',len(discordant),'discordant pairs;',len(common),'common-failure seed/variants;',len(selected),'visual reviews;',len(pairs),'old-development replay pairs;',len(probe),'episode-disjoint probe windows')
if __name__=='__main__':main()
