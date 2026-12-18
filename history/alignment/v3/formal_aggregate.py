"""Completed-only final Long subset; three-seed SD and matched task-cluster intervals."""
from .common import *
import statistics,random
import numpy as np
from .report import csv_write

PAIRS=[('svam_cosmos','svam_structure_control'),('svam_cosmos','frozen_video_baseline'),('robustwam_cosmos','robustwam_query_control'),('robustwam_cosmos','continued_baseline'),('agra_cosmos','continued_baseline'),('agra_cosmos','frozen_video_baseline')]
CATEGORIES={'Light Conditions':'light','Background Textures':'background','Sensor Noise':'noise'}

def main():
 if not (ROOT/'formal_training_complete_v3.json').exists():
  write(BASE/'evidence/formal_results_progress.json',{'updated_UTC':utc(),'state':'formal_training_incomplete','final_outcomes_not_read':True});print('Formal training incomplete; no final outcomes read');return False
 config=json.loads((ROOT/'formal_config_v3.json').read_text());protocol=json.loads((ROOT/'final_protocol_v3.json').read_text());plan=json.loads((ROOT/'formal_analysis_plan_v3.json').read_text());assert plan['paired_comparisons']==[list(p) for p in PAIRS] and plan['bootstrap_seed']==911;runs={};paths={};progress=[]
 specs=[(m,s) for m in config['methods'] for s in [0,1,2]]+[('C0_reference',0)]
 for mode,seed in specs:
  path=BASE/'outputs/formal_evaluation'/mode/f'seed{seed}/attempt0/status.json';d=json.loads(path.read_text()) if path.exists() else {};progress.append({'mode':mode,'seed':seed,'status':d.get('status','not_run'),'recorded_cases':len(d.get('results',[]))})
  if d.get('status')=='completed' and len(d['results'])==149:runs[mode,seed]=d;paths[mode,seed]=path.parent
 write(BASE/'evidence/formal_results_progress.json',{'updated_UTC':utc(),'state':'all_complete' if len(runs)==22 else 'final_evaluation_incomplete','models_complete':len(runs),'models_planned':22,'models':progress})
 if len(runs)!=22:print('Final models complete:',len(runs),'/22; unrun scores remain empty');return False
 cases=[];by_seed=[];by_task=[];index={};all_pairing=True
 for (mode,seed),d in runs.items():
  assert d['contract']['formal_config']==config['identity_sha256'] and d['protocol_identity']==protocol['identity_sha256'];own=[];clean_states={};plus_i=0;clean_i=0;paired=True
  for r in d['results']:
   suite=r['suite_v3'];i=clean_i if suite=='clean' else plus_i;spec=protocol[suite][i];assert r['status']=='completed' and type(r['success']) is bool and r['reset_and_all_chunk_seeds_verified'];assert r['base_task_name']==spec['base_task_name']
   if suite=='clean':assert r['init_state_id']==spec['init_state_id'];clean_i+=1
   else:assert r['id']==spec['id'] and r['name']==spec['name'];plus_i+=1
   split=('clean_new' if r['init_state_id']>=2 else 'clean_paired') if suite=='clean' else 'plus';variant='init'+str(r['init_state_id']) if suite=='clean' else str(r['id']);row={'method':mode,'training_seed':seed if mode!='C0_reference' else '', 'split':split,'base_task_name':r['base_task_name'],'variant':variant,'category':r.get('category','clean'),'success':int(r['success']),'automatic_termination':r['termination_reason'],'steps':r['steps'],'seconds':r.get('seconds',r.get('elapsed_seconds','')),'semantic_failure_label':'pending' if not r['success'] else 'not_applicable','human_review':'pending','reset_verified':True};cases.append(row);own.append(row);index[mode,seed,split,r['base_task_name'],variant]=row['success']
   state_path=paths[mode,seed]/suite/f'case{i:03d}/initial_sim_state.npy';state=np.load(state_path) if state_path.exists() else None
   if split=='clean_paired' and state is not None:clean_states[r['base_task_name']]=state
   if suite=='plus':
    original=clean_states.get(r['base_task_name']);paired=paired and state is not None and original is not None and state.shape==original.shape and bool(np.allclose(state,original,atol=1e-12,rtol=0))
  assert clean_i==60 and plus_i==89;all_pairing=all_pairing and paired
  row={'method':mode,'training_seed':seed if mode!='C0_reference' else '', 'matched_initial_states_verified':paired,'neural_chunk_median_seconds_latest_segment':d['neural_chunk_latency_seconds']['median'],'latency_scope':'latest executed segment; excludes IPC check/rendering; includes current teachers for S-VAM','torch_peak_allocated_bytes':d['peak_allocated_bytes'],'manual_failure_labels':'pending'}
  for split,count in [('clean_new',50),('clean_paired',10),('plus',89)]:
   selected=[r for r in own if r['split']==split];assert len(selected)==count;row[split+'_successes']=sum(r['success'] for r in selected);row[split+'_episodes']=count;row[split+'_rate']=row[split+'_successes']/count
  tasks=sorted({r['base_task_name'] for r in own});cells=[]
  for task in tasks:
   for split in ['clean_new','clean_paired']:
    selected=[r for r in own if r['base_task_name']==task and r['split']==split];by_task.append({'method':mode,'training_seed':row['training_seed'],'base_task_name':task,'category':split,'successes':sum(r['success'] for r in selected),'episodes':len(selected),'success_rate':statistics.mean(r['success'] for r in selected)})
  for category,short in CATEGORIES.items():
   selected=[r for r in own if r['category']==category];row[short+'_successes']=sum(r['success'] for r in selected);row[short+'_episodes']=len(selected);row[short+'_micro_rate']=row[short+'_successes']/len(selected);task_rates=[]
   for task in tasks:
    cell=[r for r in selected if r['base_task_name']==task];assert len(cell) in [2,3];rate=statistics.mean(r['success'] for r in cell);cells.append(rate);task_rates.append(rate);by_task.append({'method':mode,'training_seed':row['training_seed'],'base_task_name':task,'category':category,'successes':sum(r['success'] for r in cell),'episodes':len(cell),'success_rate':rate})
   row[short+'_task_macro_rate']=statistics.mean(task_rates)
  row['plus_task_category_macro_rate']=statistics.mean(cells);row['matched_clean0_minus_plus_macro_gap']=row['clean_paired_rate']-row['plus_task_category_macro_rate'] if paired else '';by_seed.append(row)
 statistics_rows=[]
 metrics=['clean_new_rate','clean_paired_rate','plus_rate','plus_task_category_macro_rate',*[short+'_micro_rate' for short in CATEGORIES.values()],*[short+'_task_macro_rate' for short in CATEGORIES.values()]]
 for mode in config['methods']:
  own=[r for r in by_seed if r['method']==mode];assert len(own)==3;row={'method':mode,'training_seeds':3,'scope':'fixed149-case Long visual subset; newclean50,pairedclean10,Plus89; not full LIBERO-Plus'}
  for metric in metrics:row[metric+'_mean']=statistics.mean(r[metric] for r in own);row[metric+'_sample_SD']=statistics.stdev(r[metric] for r in own)
  statistics_rows.append(row)
 comparisons=[];rng=random.Random(911)
 for mode,base in PAIRS:
  tasks=sorted({r['base_task_name'] for r in cases if r['method']==mode and r['split']=='plus'});clusters=[]
  for task in tasks:
   differences=[]
   for seed in [0,1,2]:
    for category in CATEGORIES:
     own=[r for r in cases if r['method']==mode and r['training_seed']==seed and r['split']=='plus' and r['base_task_name']==task and r['category']==category];other={r['variant']:r for r in cases if r['method']==base and r['training_seed']==seed and r['split']=='plus' and r['base_task_name']==task and r['category']==category};assert {r['variant'] for r in own}==set(other);differences.append(statistics.mean(r['success']-other[r['variant']]['success'] for r in own))
   clusters.append(statistics.mean(differences))
  draws=sorted(statistics.mean(rng.choices(clusters,k=10)) for _ in range(10000));degenerate=all(x==0 for x in clusters);comparisons.append({'method':mode,'baseline':base,'Plus_macro_difference':statistics.mean(clusters),'conditional_task_bootstrap_low95':'' if degenerate else draws[249],'conditional_task_bootstrap_high95':'' if degenerate else draws[9749],'task_clusters':10,'training_seeds':3,'bootstrap_seed':911,'scope':'conditional on these3 training seeds and selected variants; clusters retain all seeds/cases; no independent seed-case pseudoreplication','interval_note':'degenerate bootstrap suppressed; equivalence not established' if degenerate else 'conditional interval; seed SD reported separately'})
 csv_write(ROOT/'formal_by_case_v3.csv',cases);csv_write(ROOT/'formal_by_seed_v3.csv',by_seed);csv_write(ROOT/'formal_per_task_v3.csv',by_task);csv_write(ROOT/'formal_seed_statistics_v3.csv',statistics_rows);csv_write(ROOT/'formal_paired_differences_v3.csv',comparisons)
 write(ROOT/'formal_results_v3.json',{'updated_UTC':utc(),'all_complete':True,'models':22,'completed_valid_episodes':len(cases),'cases_per_model':149,'initial_state_pairing_all_valid':all_pairing,'formal_config':config['identity_sha256'],'protocol':protocol['identity_sha256'],'training_seed_statistics':statistics_rows,'paired_comparisons':comparisons,'scope':'Long visual subset only; no full-benchmark or new-task claim','human_semantic_failure_labels':'pending','no_unrun_results_imputed':True})
 print('Actual complete formal episodes:',len(cases));return True
if __name__=='__main__':main()
