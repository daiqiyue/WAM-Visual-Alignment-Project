"""Summarize executed v4 diagnostics without touching completed v3 evidence."""
from .common import *
import csv,collections,statistics,math

MODES=['frozen_video_baseline','continued_baseline','agra_cosmos','svam_cosmos','robustwam_cosmos']
GROUPS=['current_external','current_wrist','future_external','future_wrist']
def mean(values):return statistics.mean(values)
def summarize(values):
 values=list(values);return {'n':len(values),'mean':mean(values),'median':statistics.median(values),'min':min(values),'max':max(values)}
def numeric_rows(rows):
 return {k:summarize(r[k] for r in rows) for k,v in rows[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
def load_results():
 result={};sources={}
 for mode in MODES:
  paths=list((BASE/'outputs/diagnostics'/mode).glob('*/result.json'));valid=[p for p in paths if json.loads(p.read_text()).get('status')=='completed'];assert len(valid)==1,(mode,valid)
  p=valid[0];result[mode]=json.loads(p.read_text());sources[mode]={'path':str(p.relative_to(ROOT)),'sha256':sha(p)}
 return result,sources

def agra_analysis(results):
 modes=MODES[:3];summary={}
 for mode in modes:
  rows=results[mode]['paired_inputs'];assert len(rows)==30 and all(r['same_state_verified'] for r in rows);summary[mode]={}
  for cat in sorted({r['category'] for r in rows}):
   rs=[r for r in rows if r['category']==cat];summary[mode][cat]={'n':len(rs),'features':{layer:{g:numeric_rows([r[layer][g] for r in rs]) for g in GROUPS} for layer in ['p8','p17','teacher']},'actions':numeric_rows([r['action_change'] for r in rs]),'gripper_total_disagreements':sum(r['action_change']['gripper_disagreements_out_of8'] for r in rs),'gripper_total_action_steps':len(rs)*8}
 deltas={}
 for control in modes[:2]:
  ref={r['pair_id']:r for r in results[control]['paired_inputs']};deltas[control]={}
  for cat in summary['agra_cosmos']:
   rs=[r for r in results['agra_cosmos']['paired_inputs'] if r['category']==cat]
   deltas[control][cat]={'features':{l:{g:{m:summarize(r[l][g][m]-ref[r['pair_id']][l][g][m] for r in rs) for m in ['cosine','centered_spatial_cosine','relative_L2']} for g in GROUPS} for l in ['p8','p17']},'action_change_deltas':{k:summarize(r['action_change'][k]-ref[r['pair_id']]['action_change'][k] for r in rs) for k in rs[0]['action_change']}}
 natural=results['agra_cosmos']['AGRA_teacher_readout'];grad=results['agra_cosmos']['AGRA_group_gradients'];assert len(natural)==20 and len(grad)==4
 readout={metric:{g:numeric_rows([r[metric][g] for r in natural]) for g in GROUPS} for metric in ['projector_vs_target','repeat_current_vs_future']}
 gains={g:{'projector_minus_repeat_cosine':summarize(r['projector_vs_target'][g]['cosine']-r['repeat_current_vs_future'][g]['cosine'] for r in natural),'projector_beats_repeat_windows':sum(r['projector_vs_target'][g]['cosine']>r['repeat_current_vs_future'][g]['cosine'] for r in natural),'n':len(natural)} for g in GROUPS[2:]}
 with (BASE/'all_discordant_cases.csv').open(newline='') as f:cases=list(csv.DictReader(f))
 discordants={control:{'total':len([r for r in cases if r['baseline']==control]),'by_category':{c:dict(collections.Counter(r['direction'] for r in cases if r['baseline']==control and r['category']==c)) for c in sorted({r['category'] for r in cases})},'by_task':{t:dict(collections.Counter(r['direction'] for r in cases if r['baseline']==control and r['base_task_name']==t)) for t in sorted({r['base_task_name'] for r in cases if r['baseline']==control})}} for control in modes[:2]}
 weight=json.loads((ROOT/'formal_config_v3.json').read_text())['alignment_weight'];assert weight==.1
 return {'scope':'single trained seed0; 30 fixed old-development physical-state-matched pairs (10 tasks x3 categories), one fixed phase/task. No new rollout success scores.','paired_summary':summary,'AGRA_minus_control_paired_deltas':deltas,'teacher_projector_validation':readout,'future_readout_vs_repeat':gains,'group_gradient_summary':numeric_rows(grad),'future_to_current_gradient_norm_ratio':summarize(r['future_alignment_gradient_norm']/r['current_alignment_gradient_norm'] for r in grad),'original_alignment_weight':weight,'weighted_group_to_action_gradient_norm_ratio':{group:summarize(weight*.5*r[group+'_alignment_gradient_norm']/r['action_gradient_norm'] for r in grad) for group in ['current','future']},'gradient_weighting_caution':'Reported alignment gradients are unweighted per392-token group means; original weight is0.1 and each group contributes half. Weighted norm ratios exclude the additional video objective and optimizer preconditioning; these are not optimizer-step ratios. Four eval-action-mode windows cannot establish consistent training gradient conflict.','discordants':discordants,'limitations':['High future-token invariance with fixed Gaussian noise is not evidence of useful future semantics.','Teacher patch features themselves change under background/noise; they are not invariant gold standards.','Small descriptive feature changes do not establish mediation of individual final-case wins.','Projector is diagnostic; action reads actual video hidden states, not the discarded projector output.','No new relative-position probe; no causal current-versus-future objective ablation.']}

def svam_analysis(result):
 rows=result['samples'];assert len(rows)==20
 interventions={}
 for branch in ['semantic','geometry']:
  interventions[branch]={}
  for replacement in ['repeat_predicted_current','repeat_online_current','reverse_future_time']:
   rs=[a for r in rows for a in r['future_only_interventions'] if a['branch']==branch and a['replacement']==replacement];assert len(rs)==20
   interventions[branch][replacement]={'actions':numeric_rows(rs),'nonzero_translation_windows':sum(r['physical_translation_RMS']>0 for r in rs),'gripper_total_disagreements':sum(r['gripper_disagreements_out_of8'] for r in rs),'checks_preserved_current_other_branch_raw_video':all(r['current_prediction_other_branch_and_raw_video_unchanged'] for r in rs),'RMS_matched_per_future_time_view':all(r['matched_future_RMS_per_time_view'] for r in rs)}
 return {'scope':'single trained seed0;20 fixed validation windows/10 disjoint episodes, four fixed action-loss gradient windows; frozen policy, no new rollout.','context_contributions':{k:summarize(r['context_input_contribution_RMS'][k] for r in rows) for k in rows[0]['context_input_contribution_RMS']},'context_weight_Frobenius':{k:summarize(r['context_weight_block_Frobenius'][k] for r in rows) for k in rows[0]['context_weight_block_Frobenius']},'fusion_residual_to_raw_RMS_ratio':summarize(r['fusion_residual_to_raw_RMS_ratio'] for r in rows),'representation_redundancy':{b:numeric_rows([r['representation_redundancy'][b] for r in rows]) for b in ['semantic','geometry']},'future_only_RMS_matched_interventions':interventions,'branch_gradients':{b:numeric_rows([r[b] for r in result['gradients']]) for b in ['semantic','geometry']},'sources':['raw action-path post17 video','online DINOv2 current reference inside semantic decoder','online DA3 current reference inside geometry decoder','self-generated-target-trained semantic prediction atcurrent/future times','self-generated-target-trained geometry prediction atcurrent/future times'],'limitations':['Input contribution RMS is before fusion nonlinearities, not a causal attribution score.','Future-time perturbation tests reading/sensitivity, not correctness or control benefit.','Current-reference overlap does not alone prove redundancy; generated target/online-reference domains differ.','Raw-video gradient not re-enabled in frozen S-VAM; branch gradients measured with original frozen raw video.','No new closed-loop branch ablation; previous near-black generated targets remain part of historical training.']}

def robust_analysis(result):
 rows=result['matched_times'];assert len(rows)==240
 times={}
 for split in ['train','validation']:
  times[split]={}
  for t in [1,.75,.5,.25]:
   rs=[r for r in rows if r['split']==split and r['action_noise_time']==t];times[split][str(t)]={condition:numeric_rows([r[condition] for r in rs]) for condition in ['sampler','noisy_GT_action']}
   times[split][str(t)]['raw_query_GT_sampler_relative_L2']=summarize(r['raw_query_GT_sampler_relative_L2'] for r in rs)
   times[split][str(t)]['raw_query_GT_sampler_max_abs']=summarize(r['raw_query_GT_sampler_max_abs'] for r in rs)
   times[split][str(t)]['per_time_view_cosine']={condition:[[mean(r[condition]['per_time_view_cosine'][i][v] for r in rs) for v in range(2)] for i in range(4)] for condition in ['sampler','noisy_GT_action']}
 # Additional descriptive readout of the already bounded saved queries: no new
 # model execution, samples, fits or hyperparameters.
 import torch
 torch.set_num_threads(4)
 from torch.nn import functional as F
 import itertools
 cache=BASE/'outputs/diagnostics/robustwam_cosmos'/result['job_id']/'bounded_query_probe_samples.pt';saved=torch.load(cache,map_location='cpu',weights_only=False);temporal={}
 for split in ['train','validation']:
  temporal[split]={}
  for source in ['q_sampler_t050','q_gt_t050','q_sampler_t025','head_sampler_t050','target']:
   measurements=[]
   for item in saved:
    if item['split']!=split:continue
    x=item[source].float().reshape(4,2,-1);xn=F.normalize(x,dim=-1)
    cs=torch.stack([(xn[i]*xn[j]).sum(-1) for i,j in itertools.combinations(range(4),2)])
    measurements.append({'within_view_temporal_pair_cosine':float(cs.mean()),'temporal_std_to_RMS':float(x.std(0,unbiased=False).square().mean().sqrt()/x.square().mean().sqrt().clamp_min(1e-8))})
   temporal[split][source]=numeric_rows(measurements)
 return {'scope':'single trained seed0;40 train windows/20 episodes,20 validation windows/10 disjoint episodes; same video noise/state/action epsilon at four identical action-noise times; no optimization.','same_time':times,'saved_raw_query_temporal_readout':temporal,'fixed_episode_disjoint_linear_probes':result['probes'],'sampled_action_vs_demo':{split:numeric_rows([r for r in result['sampled_action_differences'] if r['split']==split]) for split in ['train','validation']},'same_time_t1_agreement_all_samples':result['same_time_t1_agreement_all_samples'],'manual_sampler_equals_native_all60':True,'teacher_after_sampling_all_windows':all(r['teacher_only_after_sampling'] for r in rows),'bounded_query_cache_bytes':result['query_cache_bytes'],'dropout_eval_probabilities':result['dropout_probabilities'],'limitations':['Different sampled and demonstration actions may correspond to different correct futures.','Temporal delta error and within-view shuffle separate timing from camera identity; short-horizon current similarity is still substantial.','Fixed small ridge probes test one accessible readout, not all possible query information; even current-only projected probe cannot match identity repeat-current, exposing capacity/sample limits.','Current teacher is available only to diagnostic probes, not deployed query inputs.','Raw-query noncollapse and predictability do not imply the deployed learned head or action head exploits those differences.','No higher-LR retry or alternative head/layer/teacher search.']}

def main():
 verify_v3();results,sources=load_results();replay=json.loads((BASE/'outputs/replay_pairs/status.json').read_text());assert len(replay['cases'])==30 and all(r['valid_same_state_pair'] for r in replay['cases']);reviews=json.loads((BASE/'evidence/visual_review_summary.json').read_text());assert reviews['completed']==26
 report={'status':'completed','created_UTC':utc(),'v3_immutable_verified':True,'v3_formal_episodes':3278,'new_v3_final_rollouts':0,'new_policy_training':False,'same_state_pair_audit':{'pairs':30,'max_full_state_difference':max(r['state_max_abs_difference'] for r in replay['cases']),'max_proprio_difference':max(r['proprio_max_abs_difference'] for r in replay['cases']),'max_camera_geometry_difference':max(r['camera_geometry_max_abs_difference'] for r in replay['cases']),'all_instructions_identical':all(r['instruction_equal'] for r in replay['cases'])},'sources':sources,'AGRA':agra_analysis(results),'S_VAM':svam_analysis(results['svam_cosmos']),'Robust_WAM':robust_analysis(results['robustwam_cosmos']),'visual_review':{'completed':26,'human_confirmations':0,'stage_counts':reviews['stage_counts'],'source':'alignment/v4/evidence/visual_review_summary.json','not_a_failure_prevalence_estimate':True},'reused_prior_evidence':json.loads((BASE/'evidence/reused_diagnostics.json').read_text()),'correction_decision':'See correction_plan.md; no policy training was started by these diagnostic jobs.'}
 write(BASE/'mechanism_diagnostics.json',report);figures(report);verify_v3();print('Executed mechanism aggregation complete')

def figures(report):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 dest=BASE/'figures';dest.mkdir(exist_ok=True)
 colors=['#777777','#4477aa','#228833'];names=['Frozen','Continued','AGRA'];modes=MODES[:3];cats=['Light Conditions','Background Textures','Sensor Noise']
 fig,axes=plt.subplots(1,2,figsize=(11,4));x=np.arange(3)
 for i,mode in enumerate(modes):
  means=[mean(report['AGRA']['paired_summary'][mode][cat]['features']['p17'][g]['cosine']['mean'] for g in GROUPS[:2]) for cat in cats];actions=[report['AGRA']['paired_summary'][mode][cat]['actions']['physical_translation_RMS']['mean'] for cat in cats]
  axes[0].bar(x+(i-1)*.23,means,.23,label=names[i],color=colors[i]);axes[1].bar(x+(i-1)*.23,actions,.23,color=colors[i])
 for ax in axes:ax.set_xticks(x,['Light','Background','Noise']);ax.spines[['top','right']].set_visible(False)
 axes[0].set_ylabel('Clean/perturbed post17 cosine');axes[0].set_ylim(.7,1);axes[0].set_title('Current tokens, mean of two cameras');axes[0].legend();axes[1].set_ylabel('Executed translation command RMS difference');axes[1].set_title('Same state, fixed noise; no success scores')
 fig.suptitle('30 fixed old-development pairs; one trained seed');fig.tight_layout();fig.savefig(dest/'agra_same_state.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4));s=report['S_VAM'];keys=list(s['context_contributions']);axes[0].bar(['Raw video','Semantic','Geometry'],[s['context_contributions'][k]['mean'] for k in keys],color=['#777777','#4477aa','#ee7733']);axes[0].set_ylabel('Context linear contribution RMS');axes[0].set_title('Before fusion nonlinearity; not attribution')
 for i,b in enumerate(['semantic','geometry']):axes[1].bar(np.arange(3)+(i-.5)*.3,[s['future_only_RMS_matched_interventions'][b][k]['actions']['physical_translation_RMS']['mean'] for k in ['repeat_predicted_current','repeat_online_current','reverse_future_time']],.3,label=b)
 axes[1].set_xticks(range(3),['Predicted current','Online current','Reverse future']);axes[1].set_ylabel('Executed translation command RMS change');axes[1].legend();axes[1].set_title('Future branch only, matched RMS')
 fig.suptitle('S-VAM:20 validation windows; intervention change is not benefit');fig.tight_layout();fig.savefig(dest/'svam_future_branch.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4));r=report['Robust_WAM'];times=['1','0.75','0.5','0.25'];validation=r['same_time']['validation']
 for condition,label in [('sampler','Actual sampler'),('noisy_GT_action','Noisy GT action')]:axes[0].plot(range(4),[validation[t][condition]['absolute_future_cosine']['mean'] for t in times],marker='o',label=label)
 axes[0].axhline(validation['0.5']['sampler']['repeat_current_future_cosine']['mean'],color='gray',ls='--',label='Repeat current');axes[0].set_xticks(range(4),times);axes[0].set_xlabel('Action-noise time');axes[0].set_ylabel('Deployed head future cosine');axes[0].legend();axes[0].set_title('Same time, different action trajectories')
 probes=r['fixed_episode_disjoint_linear_probes'];axes[1].bar(range(len(probes)),[p['future_cosine'] for p in probes]);axes[1].axhline(probes[0]['repeat_current_future_cosine'],color='gray',ls='--');axes[1].set_xticks(range(len(probes)),['Current','Q sample .5','Q GT .5','Q sample .25','Head .5','Current+Q'],rotation=25,ha='right');axes[1].set_ylabel('Validation probe future cosine');axes[1].set_title('Fixed ridge;10 heldout episodes, no tuning')
 fig.suptitle('Robust-WAM diagnosis; different actions can imply different futures');fig.tight_layout();fig.savefig(dest/'robust_query_head.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
