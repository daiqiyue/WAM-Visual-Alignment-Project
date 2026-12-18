"""Independent completed-trial audit and explicitly supplemental credibility checks."""
from .common import *
from .report import csv_write
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import csv,itertools,statistics
import numpy as np

PAIRS=[('svam_cosmos','svam_structure_control'),('svam_cosmos','frozen_video_baseline'),('robustwam_cosmos','robustwam_query_control'),('robustwam_cosmos','continued_baseline'),('agra_cosmos','continued_baseline'),('agra_cosmos','frozen_video_baseline')]

def main():
 final=json.loads((ROOT/'formal_results_v3.json').read_text());assert final['all_complete'] and final['completed_valid_episodes']==3278 and final['initial_state_pairing_all_valid']
 config=json.loads((ROOT/'formal_config_v3.json').read_text());protocol=json.loads((ROOT/'final_protocol_v3.json').read_text());gate=json.loads((ROOT/'formal_training_complete_v3.json').read_text())
 assert final['formal_config']==config['identity_sha256'] and final['protocol']==protocol['identity_sha256']
 for name in ['formal_config_v3.json','formal_evaluator_lock_v3.json']:
  for source,sha in json.loads((ROOT/name).read_text())['source_sha256'].items():assert hashlib.sha256((BASE/source).read_bytes()).hexdigest()==sha
 old=json.loads((BASE/'evidence/before_asset_recovery_clean_manifest.json').read_text());old_hashes={(r['method'],r['seed'],r['clean_index']):r['files'] for r in old['trials']}
 todo=[];sources={};checkpoints={};run_digests={}
 for mode in config['methods']+['C0_reference']:
  for seed in ([0] if mode=='C0_reference' else config['training_seeds']):
   folder=BASE/'outputs/formal_evaluation'/mode/f'seed{seed}/attempt0';status_path=folder/'status.json';status=json.loads(status_path.read_text());contract=status['contract'];assert status['status']=='completed' and len(status['results'])==149 and 'H100' in status['GPU']
   assert contract['formal_config']==config['identity_sha256'] and status['protocol_identity']==protocol['identity_sha256']
   for name,sha in contract['sources'].items():
    if name not in sources:sources[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    assert sources[name]==sha
   row=next(r for r in gate['models'] if r['mode']==mode and r['training_seed']==seed) if mode!='C0_reference' else {'checkpoint':gate['C0_reference_checkpoint'],'sha256':contract['checkpoint_sha256']}
   h=hashlib.sha256()
   with (ROOT/row['checkpoint']).open('rb') as stream:
    while block:=stream.read(8*1024*1024):h.update(block)
   assert h.hexdigest()==row['sha256']==contract['checkpoint_sha256'];checkpoints[mode+'_seed'+str(seed)]=h.hexdigest();run_digests[mode+'_seed'+str(seed)]=hashlib.sha256(status_path.read_bytes()).hexdigest()
   indices={'clean':0,'plus':0}
   for result in status['results']:
    suite=result['suite_v3'];i=indices[suite];indices[suite]+=1;spec=protocol[suite][i]
    assert result['base_task_name']==spec['base_task_name']
    if suite=='clean':assert result['init_state_id']==spec['init_state_id']
    else:assert result['id']==spec['id'] and result['name']==spec['name']
    todo.append((mode,seed,suite,i,folder/suite/f'case{i:03d}',result,old_hashes.get((mode,seed,i)) if suite=='clean' else None))
   assert indices=={'clean':60,'plus':89}
 def audit(item):
  mode,seed,suite,index,folder,result,previous=item;assert result['status']=='completed' and type(result['success']) is bool and result['reset_and_all_chunk_seeds_verified']
  raw={n:(folder/n).read_bytes() for n in ['metadata.json','reset.json','action_trace.jsonl','initial_sim_state.npy']};meta=json.loads(raw['metadata.json']);reset=json.loads(raw['reset.json']);trace=[json.loads(x) for x in raw['action_trace.jsonl'].splitlines()]
  for key in ['success','steps','base_task_name','termination_reason']:assert meta[key]==result[key]
  assert reset['counter']==reset['action_chunk_index']==reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
  assert len(trace)==(result['steps']+7)//8 and all(x['chunk']==i and x['counter_before']==i and x['video_seed']==7+i and x['action_seed']==8+i and x['shape']==[8,7] and x['all_finite'] for i,x in enumerate(trace))
  actions=np.load(folder/'actions.npy');assert actions.shape==(result['steps'],7) and np.isfinite(actions).all() and np.isin(actions[:,6],[-1,1]).all()
  if previous:assert all(hashlib.sha256(raw[n]).hexdigest()==sha for n,sha in previous.items()),'Previously completed clean record changed'
  assert result['termination_reason']==('simulator_success' if result['success'] else '520_step_limit')
  return suite,len(trace),int(previous is not None)
 with ThreadPoolExecutor(max_workers=8) as pool:audited=list(pool.map(audit,todo))
 assert len(audited)==3278 and sum(x[2] for x in audited)==1320
 write(BASE/'evidence/formal_final_integrity.json',{'checked_UTC':utc(),'status':'passed','episodes':len(audited),'suites':dict(Counter(x[0] for x in audited)),'neural_chunks_independently_audited':sum(x[1] for x in audited),'before_repair_clean_trials_byte_identical':1320,'all_action_arrays_finite_with_executed_gripper_encoding':True,'source_contracts_and_checkpoint_sha256_verified':True,'checkpoints':checkpoints,'status_file_sha256':run_digests,'human_semantic_failure_labels':'pending'})
 seeds=list(csv.DictReader((ROOT/'formal_by_seed_v3.csv').open()));tasks=list(csv.DictReader((ROOT/'formal_per_task_v3.csv').open()));planned=list(csv.DictReader((ROOT/'formal_paired_differences_v3.csv').open()));comparisons=[];task_rows=[]
 for method,baseline in PAIRS:
  a={r['training_seed']:r for r in seeds if r['method']==method};b={r['training_seed']:r for r in seeds if r['method']==baseline};delta=[float(a[s]['plus_task_category_macro_rate'])-float(b[s]['plus_task_category_macro_rate']) for s in ['0','1','2']]
  aa=defaultdict(list);bb=defaultdict(list)
  for r in tasks:
   if r['category'] not in ['clean_new','clean_paired']:
    if r['method']==method:aa[r['base_task_name']].append(float(r['success_rate']))
    if r['method']==baseline:bb[r['base_task_name']].append(float(r['success_rate']))
  clusters=[statistics.mean(aa[t])-statistics.mean(bb[t]) for t in sorted(aa)];clusters=[0.0 if abs(x)<1e-12 else x for x in clusters];assert len(clusters)==10
  for task,d in zip(sorted(aa),clusters):task_rows.append({'method':method,'baseline':baseline,'base_task_name':task,'paired_macro_difference':d})
  # Added after outcomes, applied to all six pairs: a sensitivity check only.
  # Each task's entire seed/category block flips together, never individual cases.
  observed=abs(sum(clusters));p=sum(abs(sum(s*d for s,d in zip(signs,clusters)))>=observed-1e-12 for signs in itertools.product([-1,1],repeat=10))/1024
  primary=next(r for r in planned if r['method']==method and r['baseline']==baseline);assert abs(float(primary['Plus_macro_difference'])-statistics.mean(clusters))<1e-12
  row={'method':method,'baseline':baseline,'planned_macro_difference':float(primary['Plus_macro_difference']),'planned_conditional_bootstrap_low95':float(primary['conditional_task_bootstrap_low95']),'planned_conditional_bootstrap_high95':float(primary['conditional_task_bootstrap_high95']),'seed0_macro_difference':delta[0],'seed1_macro_difference':delta[1],'seed2_macro_difference':delta[2],'clean_mean_difference':statistics.mean(float(a[s]['clean_new_rate'])-float(b[s]['clean_new_rate']) for s in a),'positive_tasks':sum(x>0 for x in clusters),'negative_tasks':sum(x<0 for x in clusters),'zero_tasks':sum(x==0 for x in clusters),'supplemental_posthoc_task_signflip_two_sided_p':p,'supplemental_posthoc_Holm_p':None,'supplemental_assumption':'task effects sign-exchangeable under the null; all3 seeds/category cases stay bundled; not preregistered and not a replacement for planned bootstrap'}
  for cat in ['light','background','noise']:row[cat+'_macro_difference']=statistics.mean(float(a[s][cat+'_task_macro_rate'])-float(b[s][cat+'_task_macro_rate']) for s in a)
  comparisons.append(row)
 adjusted=0
 for rank,row in enumerate(sorted(comparisons,key=lambda r:r['supplemental_posthoc_task_signflip_two_sided_p'])):
  adjusted=max(adjusted,min(1,(6-rank)*row['supplemental_posthoc_task_signflip_two_sided_p']));row['supplemental_posthoc_Holm_p']=adjusted
 csv_write(ROOT/'formal_credibility_checks_v3.csv',comparisons);csv_write(ROOT/'formal_task_differences_v3.csv',task_rows)
 write(BASE/'evidence/formal_credibility_analysis.json',{'updated_UTC':utc(),'planned_analysis_unchanged':True,'supplemental_tests_added_after_outcomes':True,'supplemental_all_six_pairs_reported':True,'six_pairs':comparisons,'conclusion':'AGRA has the strongest limited positive signal versus continued baseline; bootstrap is conditional, supplementary paired-task test and multiplicity do not establish strong statistical evidence. S-VAM and Robust-WAM show no clear OOD benefit versus matched controls. No broad/full-benchmark claim.'})
 print('Independent full audit passed:',len(audited),'episodes;',sum(x[1] for x in audited),'chunks')
 print(json.dumps(comparisons,indent=2))
if __name__=='__main__':main()
