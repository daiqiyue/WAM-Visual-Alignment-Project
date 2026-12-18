from .common import *
import csv,collections,statistics
import numpy as np
def savecsv(p,rows):
 with Path(p).open('w',newline='') as f:w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def delta(a,b):
 x=a-b;return {'translation_RMS':float(np.sqrt(np.mean(x[:,:3]**2))),'rotation_RMS':float(np.sqrt(np.mean(x[:,3:6]**2))),'gripper_disagreements':int(np.count_nonzero(x[:,6])),'paired_command_steps':len(x)}
def main():
 plan=verify();rows=[];lookup={};precision=[]
 for model in plan['models']:
  mode=model['mode'];out=BASE/'outputs/closedloop'/mode;status=json.loads((out/'status.json').read_text());assert status['status']=='completed' and len(status['results'])==60
  for spec in plan['cases']:
   pairing=json.loads((out/spec['suite']/spec['case_id']/'pairing.json').read_text());assert pairing['paired_initial_states_exact'] and pairing['paired_initial_images_proprio_instruction_exact']
   for condition in plan['conditions']:
    path=out/spec['suite']/spec['case_id']/condition;d=json.loads((path/'metadata.json').read_text());assert d['status']=='completed' and d['reset_and_all_chunk_seeds_verified'];assert d['checkpoint_sha256']==model['sha256'] and d['v5_contract']==digest(status['contract'])
    actions=np.load(path/'actions.npy');assert actions.shape==(d['steps'],7) and np.isfinite(actions).all();assert set(np.unique(actions[:,6])).issubset({-1,1});traces=[json.loads(x) for x in (path/'action_trace.jsonl').read_text().splitlines()];assert len(traces)==(d['steps']+7)//8 and all(t['chunk']==i and t['video_seed']==7+i and t['action_seed']==8+i for i,t in enumerate(traces));reset=json.loads((path/'reset.json').read_text());assert reset['counter']==0 and reset['RNG_seed']==7 and reset['reference_cache_entries_after']==0
    intervention=json.loads((path/'intervention.json').read_text());assert intervention['RNG_unchanged_by_intervention'] and intervention['T0_preserved'] and intervention['no_real_future_input']
    row={'mode':mode,'training_seed':0,'action_updates':5000,'condition':condition,'case_id':spec['case_id'],'task_index':spec['task_index'],'base_task_name':spec['spec']['base_task_name'],'suite':spec['suite'],'category':'clean' if spec['suite']=='clean' else spec['spec']['category'],'variant':'init0' if spec['suite']=='clean' else spec['spec']['id'],'success':int(d['success']),'termination_reason':d['termination_reason'],'steps':d['steps'],'elapsed_seconds':d.get('seconds',d.get('elapsed_seconds')),'initial_state_sha256':sha(path/'initial_sim_state.npy'),'checkpoint_sha256':model['sha256'],'plan_identity':plan['identity_sha256'],'source_contract_sha256':digest(status['contract']),'source':'new v5 old-development; not v3 final','job_id':d['job_id'],'pairing_verified':True,'metadata':str((path/'metadata.json').relative_to(ROOT)),'video':str((path/'simulator_rollout.mp4').relative_to(ROOT)),'native_success':None,'paired_outcome':None,'first_chunk_translation_RMS_vs_native':None,'first_chunk_rotation_RMS_vs_native':None,'first_chunk_gripper_disagreements':None,'shared_prefix_translation_RMS_state_confounded':None,'shared_prefix_steps':None}
    prior_infra=mode=='svam_structure_control' and spec['case_id']=='task00_plus' and condition=='native'
    row.update(prior_infrastructure_attempts=1 if prior_infra else 0,prior_infrastructure_failure_record='alignment/v5/evidence/structure_control_infrastructure_failure.json' if prior_infra else '',zero_policy_actions_in_prior_infrastructure_attempt=True if prior_infra else None)
    rows.append(row);lookup[mode,spec['case_id'],condition]={'row':row,'actions':actions,'input':json.loads((path/'first_input.json').read_text()),'state':np.load(path/'initial_sim_state.npy')}
    if condition=='native':precision.append({'mode':mode,'case_id':spec['case_id'],'category':row['category'],**json.loads((path/'fusion_precision.json').read_text())})
 assert len(rows)==120;paired=[];summary={}
 for model in plan['models']:
  mode=model['mode'];summary[mode]={}
  for suite in ['clean','plus','all']:
   specs=[x for x in plan['cases'] if suite=='all' or x['suite']==suite];summary[mode][suite]={}
   for condition in plan['conditions']:
    own=[lookup[mode,spec['case_id'],condition]['row'] for spec in specs];native=[lookup[mode,spec['case_id'],'native']['row'] for spec in specs];loss=[o['case_id'] for o,n in zip(own,native) if n['success'] and not o['success']];gain=[o['case_id'] for o,n in zip(own,native) if o['success'] and not n['success']]
    summary[mode][suite][condition]={'successes':sum(r['success'] for r in own),'trials':len(own),'native_success_intervention_fail':loss,'native_fail_intervention_success':gain,'net_intervention_minus_native':len(gain)-len(loss)}
  for spec in plan['cases']:
   native=lookup[mode,spec['case_id'],'native']
   for condition in plan['conditions']:
    own=lookup[mode,spec['case_id'],condition];assert own['input']==native['input'] and np.array_equal(own['state'],native['state']);first=delta(own['actions'][:8],native['actions'][:8]);n=min(len(own['actions']),len(native['actions']));prefix=delta(own['actions'][:n],native['actions'][:n]);row=own['row'];row.update(native_success=native['row']['success'],paired_outcome='same_success' if row['success']==row['native_success']==1 else 'same_failure' if row['success']==row['native_success']==0 else 'native_success_intervention_fail' if row['native_success'] else 'native_fail_intervention_success',first_chunk_translation_RMS_vs_native=first['translation_RMS'],first_chunk_rotation_RMS_vs_native=first['rotation_RMS'],first_chunk_gripper_disagreements=first['gripper_disagreements'],shared_prefix_translation_RMS_state_confounded=prefix['translation_RMS'],shared_prefix_steps=n)
    if condition!='native':paired.append({k:row[k] for k in ['mode','case_id','suite','category','condition','native_success','success','paired_outcome','first_chunk_translation_RMS_vs_native','first_chunk_rotation_RMS_vs_native','first_chunk_gripper_disagreements','shared_prefix_translation_RMS_state_confounded','shared_prefix_steps']})
 # Also verify physical starts/observations across the two independently trained policies.
 for spec in plan['cases']:
  a=lookup['svam_cosmos',spec['case_id'],'native'];b=lookup['svam_structure_control',spec['case_id'],'native'];assert a['input']==b['input'] and np.array_equal(a['state'],b['state'])
 response_rows=[];responses={}
 for condition in plan['conditions'][1:]:
  own=[]
  for spec in plan['cases']:
   a=lookup['svam_cosmos',spec['case_id'],condition]['row'];b=lookup['svam_structure_control',spec['case_id'],condition]['row'];own.append({'case_id':spec['case_id'],'suite':spec['suite'],'condition':condition,'svam_success_change':a['success']-a['native_success'],'control_success_change':b['success']-b['native_success'],'difference_of_responses':(a['success']-a['native_success'])-(b['success']-b['native_success'])})
  responses[condition]={'svam_net_success_change':sum(r['svam_success_change'] for r in own),'control_net_success_change':sum(r['control_success_change'] for r in own),'difference_of_net_responses':sum(r['difference_of_responses'] for r in own),'different_response_cases':[r['case_id'] for r in own if r['difference_of_responses']!=0]};response_rows+=own
 savecsv(BASE/'svam_closedloop_ablation.csv',rows);savecsv(BASE/'closedloop_paired_changes.csv',paired);savecsv(BASE/'fusion_precision_native.csv',precision);savecsv(BASE/'model_response_comparison.csv',response_rows)
 raw={}
 for model in plan['models']:
  mode=model['mode'];rs=[r for r in precision if r['mode']==mode];raw[mode]={k:{'mean':statistics.mean(r[k] for r in rs),'min':min(r[k] for r in rs),'max':max(r[k] for r in rs)} for k in ['FP32_add_changed_fraction','native_head_cast_changed_fraction','FP32_changed_but_head_cast_identical_fraction','true_residual_RMS','effective_head_cast_delta_RMS','raw_feature_RMS','fusion_output_weight_Frobenius']}
 findings={'status':'completed','created_UTC':utc(),'rollouts':120,'models':summary,'model_response_comparison':responses,'paired_initial_state_and_inputs_all120':True,'same_initial_state_across_models_all20':True,'RNG_counter_cache_all_trials_verified':True,'new_policy_training_updates':0,'single_seed_exploratory_old_development':True,'formal_results_not_modified':True,'paired_action_metrics':'first8 commands generated from identical initial observation/noise; full shared-prefix differences are descriptive and state-confounded after policies diverge','native_fusion_precision':raw,'new_model_selection_from_v3_final':False,'not_human_annotations':True,'simultaneous_time_reversal_identifiability_limit':'evidence/fusion_permutation_CPU.json; context-row permutation before RMS matching; no clean temporal-order-only interpretation'};write(BASE/'closedloop_summary.json',findings);plots(rows,paired,precision);gallery(plan,rows);verify();print('All120 new trials and paired evidence validated')

def plots(rows,paired,precision):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plan=json.loads((BASE/'plan.json').read_text());dest=BASE/'figures';dest.mkdir(exist_ok=True);cols=[(mode,c) for mode in ['svam_cosmos','svam_structure_control'] for c in plan['conditions']];matrix=np.array([[next(r['success'] for r in rows if r['case_id']==s['case_id'] and r['mode']==mode and r['condition']==c) for mode,c in cols] for s in plan['cases']])
 fig,ax=plt.subplots(figsize=(10,9));ax.imshow(matrix,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');ax.set_yticks(range(20),[s['case_id'] for s in plan['cases']]);ax.set_xticks(range(6),['S-VAM native','S-VAM repeat','S-VAM reverse','Control native','Control repeat','Control reverse'],rotation=25,ha='right')
 for i in range(20):
  for j in range(6):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='black')
 ax.set_title('All20 fixed development cases, seed0;1=success,0=failure');fig.tight_layout();fig.savefig(dest/'closedloop_all_cases.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 for i,condition in enumerate(['repeat_predicted_current','reverse_future_time']):
  for mode,marker in [('svam_cosmos','o'),('svam_structure_control','x')]:
   rs=[r for r in paired if r['mode']==mode and r['condition']==condition];axs[i].plot(range(20),[r['first_chunk_translation_RMS_vs_native'] for r in rs],marker=marker,ls='none',label=mode)
  axs[i].set_title(condition);axs[i].set_xlabel('Fixed case index');axs[i].set_ylabel('First8 executed translation command RMS change');axs[i].legend(fontsize=8)
 fig.suptitle('Matched first observation/noise; subsequent full-trajectory differences are state-confounded');fig.tight_layout();fig.savefig(dest/'first_chunk_action_changes.png',dpi=180);plt.close(fig)

def gallery(plan,rows):
 import html
 root=BASE/'review_gallery';root.mkdir(exist_ok=True);parts=['<!doctype html><meta charset="utf-8"><title>v5 complete development ablation</title><style>body{max-width:1250px;margin:auto;font:16px sans-serif}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}img{max-width:100%}</style><h1>All20 fixed v5 development cases</h1><p>Both models, allthree conditions. Existing v3 final is not used. These are actual new simulator videos, not generated predictions. Same starting state/noise rule; trajectories may diverge.0human annotations.</p>']
 for spec in plan['cases']:
  parts.append('<h2>'+html.escape(spec['case_id']+' '+spec['spec']['base_task_name'])+'</h2><table><tr><th>model</th><th>native</th><th>repeat current</th><th>reverse future</th></tr>')
  for mode in ['svam_cosmos','svam_structure_control']:
   parts.append('<tr><td>'+mode+'</td>')
   for condition in plan['conditions']:
    row=next(r for r in rows if r['mode']==mode and r['condition']==condition and r['case_id']==spec['case_id']);parts.append('<td><a href="%s">success %d; %d steps — actual video</a></td>'%(html.escape(str(ROOT/row['video'])),row['success'],row['steps']))
   parts.append('</tr>')
  parts.append('</table>')
 (root/'index.html').write_text('\n'.join(parts));write(root/'manifest.json',{'selection':'all120 videos, no cherry picking','cases':plan['cases'],'sources':[{'mode':r['mode'],'condition':r['condition'],'case_id':r['case_id'],'success':r['success'],'video':r['video']} for r in rows]})
if __name__=='__main__':main()
