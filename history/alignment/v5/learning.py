"""Recover measured learning points. Missing entries stay missing."""
from .common import *
import csv,statistics,collections,re
def avg(rs,key):
 vals=[x[key] for x in rs if isinstance(x.get(key),(int,float))];return statistics.mean(vals) if vals else None
def csvfile(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(path).open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def main():
 verify();dest=BASE/'learning';dest.mkdir(exist_ok=True);points=[];updates=[];tails=[];provenance={}
 corpus=json.loads((ROOT/'alignment/v3/svam_corpus_plan.json').read_text());validation_eps={x['episode_index'] for x in corpus['validation']};assert len(validation_eps)==10
 for seed in range(3):
  root=ROOT/f'alignment/v3/outputs/distillation/seed{seed}';paths=sorted(root.glob('validation_*.json'));provenance.update({str(p.relative_to(ROOT)):sha(p) for p in paths});by_step={}
  for p in paths:
   d=json.loads(p.read_text());by_step[d['step']]=d
   assert len([r for r in d['samples'] if r['split']=='validation'])==30
   for split in ['train','validation']:
    rows=[r for r in d['samples'] if r['split']==split]
    points.append({'seed':seed,'step':d['step'],'split':split,'fixed_cases':len(rows),**{k:avg(rows,k) for k in rows[0] if k not in ['case','split']}})
  for row in map(json.loads,(root/'updates.jsonl').read_text().splitlines()):updates.append({'seed':seed,**row})
  for branch in ['semantic','geometry']:
   def value(step,key):return by_step[step]['validation'][branch+'_'+key]
   for start in [4000,6000]:
    end=8000;old=value(start,'future_mse');new=value(end,'future_mse');first={r['case']:r for r in by_step[start]['samples'] if r['split']=='validation'};last={r['case']:r for r in by_step[end]['samples'] if r['split']=='validation'}
    per_episode=collections.defaultdict(list)
    for case,row in last.items():per_episode[corpus['validation'][case-300]['episode_index']].append(row[branch+'_future_mse']-first[case][branch+'_future_mse'])
    tails.append({'seed':seed,'branch':branch,'start_step':start,'end_step':end,'validation_future_mse_start':old,'validation_future_mse_end':new,'relative_MSE_reduction_percent':100*(old-new)/old,'future_cosine_start':value(start,'future_cosine'),'future_cosine_end':value(end,'future_cosine'),'improved_cases_out_of30':sum(last[c][branch+'_future_mse']<first[c][branch+'_future_mse'] for c in last),'improved_episodes_out_of10':sum(statistics.mean(x)<0 for x in per_episode.values()),'episode_mean_MSE_change':{str(k):statistics.mean(v) for k,v in per_episode.items()},'evidence':'measured endpoints, not a fitted convergence claim'})
 csvfile(dest/'svam_measured_points.csv',points);csvfile(dest/'svam_optimizer_log_points.csv',updates);write(dest/'svam_tail_changes.json',tails)
 training=[];validation=[];modelgate=json.loads((ROOT/'formal_training_complete_v3.json').read_text())
 for mode in ['agra_cosmos','robustwam_cosmos']:
  for seed in range(3):
   ck=next(r for r in modelgate['models'] if r['mode']==mode and r['training_seed']==seed);root=(ROOT/ck['checkpoint']).parent
   assert (root/'updates.jsonl').exists();path=root/'updates.jsonl';provenance[str(path.relative_to(ROOT))]=sha(path)
   for row in map(json.loads,path.read_text().splitlines()):training.append({'mode':mode,'seed':seed,**{k:row.get(k) for k in ['step','action_loss','video_loss','alignment_loss','seconds']}})
   for p in sorted(root.glob('validation_*.json')):
    d=json.loads(p.read_text());step=int(p.stem.split('_')[-1]);rs=d['samples'];provenance[str(p.relative_to(ROOT))]=sha(p)
    validation.append({'mode':mode,'seed':seed,'step':step,'windows':d['windows'],'episodes':d['unique_episodes'],**{k:avg(rs,k) for k in ['action_loss','alignment_loss','alignment_current_cosine','alignment_future_cosine','query_future_cosine','repeat_current_teacher_future_cosine']},'query_future_cosine_means':'auxiliary head, noisy-GT-action validation; not raw query content','video_loss':'unavailable: not computed during historical validation'})
 csvfile(dest/'alignment_training_raw.csv',training);csvfile(dest/'alignment_validation_points.csv',validation)
 alignment_tail=[]
 for mode in ['agra_cosmos','robustwam_cosmos']:
  for seed in range(3):
   first=next(r for r in validation if r['mode']==mode and r['seed']==seed and r['step']==2500);last=next(r for r in validation if r['mode']==mode and r['seed']==seed and r['step']==5000)
   alignment_tail.append({'mode':mode,'seed':seed,'interval':[2500,5000],'validation_alignment_relative_reduction_percent':100*(first['alignment_loss']-last['alignment_loss'])/first['alignment_loss'],'validation_action_relative_reduction_percent':100*(first['action_loss']-last['action_loss'])/first['action_loss'],'validation_alignment_start':first['alignment_loss'],'validation_alignment_end':last['alignment_loss'],'readout_label':'current/future patch projector' if mode=='agra_cosmos' else 'auxiliary CLS head, not full query information','convergence_not_established':True})
 write(dest/'alignment_tail_changes.json',alignment_tail)
 ledger=list(csv.DictReader((ROOT/'resource_usage_v3.csv').open()));ids={'decoder_seed0':['6619834','6619911','6619944'],'decoder_seed1':['6620692'],'decoder_seed2':['6620693'],'target_generation_and_teacher_extraction':['6619417','6619565','6619566'],'archived_earlier_sampler_precision_target_attempt':['6619301']};cost={}
 for role,jobs in ids.items():
  rs=[r for r in ledger if r['job_id'] in jobs];assert len(rs)==len(jobs);cost[role]={'jobs':rs,'sum_allocated_wall_seconds':sum(int(r['elapsed_seconds']) for r in rs),'allocated_GPU_hours':sum(float(r['allocated_GPU_hours']) for r in rs),'training_loop_only_seconds':None,'scope':'Slurm active allocation including setup/validation/checkpoints; loop-only wall time not separately logged'}
 metadata=[json.loads(p.read_text()) for p in (ROOT/'alignment/v3/outputs/svam_targets').glob('case*/metadata.json')];assert len(metadata)==330
 cost['target_recorded_generation_seconds_sum']=sum(r['generation_seconds'] for r in metadata);cost['target_generation_seconds_scope']='Includes20-step generation, first-hidden/native-trajectory comparison and RGB conversion; excludes teacher extraction/video file writing/setup. Not total allocated time.'
 cost['retained_target_job_provenance']={'6619417':{'new_retained_cases':30,'range':'0..29'},'6619565':{'new_retained_cases':150,'range':'even30..328;15 existing cases reused'},'6619566':{'new_retained_cases':150,'range':'odd31..329;15 existing cases reused'},'verification':'GENERATED lines in saved job logs; status generated counts also include reused cases. Earlier6619301 produced30 archived precision-attempt targets, not retained target corpus.'}
 cost['300_training_targets_unique_episodes']=len({r['episode_index'] for r in corpus['train']});cost['30_validation_targets_unique_episodes']=len(validation_eps)
 summary={'created_UTC':utc(),'S_VAM':{'optimizer_updates_per_seed':8000,'branches_updated':'semantic+geometry summed MSE in the same optimizer.step; independent parameter branches, shared global gradient clipping','batch_size':1,'gradient_accumulation':1,'clip_exposures_per_seed':8000,'per_target_exposure_counts':{'first200_targets':27,'last100_targets':26},'equivalent_passes_over300_targets':8000/300,'LR':1e-4,'scheduler':'none; constant LR AdamW,weight_decay1e-8,global_grad_clip1','frozen':'C0 video/text/VAE and all teacher-generated targets; decouplers only trained; current-reference/first-hidden cache fixed one trajectory per case','train_eval_probe':'30 fixed train cases0,10,...290; not all300; update loss every25 steps is a single rotating target','validation':'30 fixed cases/10 disjoint episodes; current/future frames and fixed noise are not independent demonstrations','measured_validation_steps':{str(seed):sorted({r['step'] for r in points if r['seed']==seed}) for seed in range(3)},'unavailable':['per-time/per-view decoupler prediction curves','separately logged optimization-only seconds'],'tail_changes':tails},'alignment_validation':'AGRA/Robust historical142 windows/71 heldout episodes; no new teacher/backbone evaluations','alignment_tail_changes':alignment_tail,'alignment_missing':['validation video FM loss','per-view readout curves','AGRA repeat-current curve (only existing v4 endpoint readout)','Robust temporal-delta curve (only existing v4 endpoint readout)'],'GPU_supplement_run':False,'cost':cost,'source_hashes':provenance}
 write(dest/'summary.json',summary);plots(points,updates,training,validation);report(summary,points,validation);verify();print('Recovered existing learning curves without training or GPU use')

def plots(points,updates,training,validation):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 folder=BASE/'figures';folder.mkdir(exist_ok=True);colors=['#4477aa','#ee7733','#228833']
 repeat_path=BASE/'learning/repeat_current_CPU.json';repeat=json.loads(repeat_path.read_text())['mean'] if repeat_path.exists() else None
 fig,axs=plt.subplots(2,2,figsize=(12,8))
 for bi,branch in enumerate(['semantic','geometry']):
  for seed in range(3):
   for split,style in [('train','--'),('validation','-')]:
    rs=sorted([r for r in points if r['seed']==seed and r['split']==split],key=lambda r:r['step']);axs[bi,0].plot([r['step'] for r in rs],[r[branch+'_future_mse'] for r in rs],style,marker='.',color=colors[seed],label=f'seed{seed} {split}')
   rs=sorted([r for r in points if r['seed']==seed and r['split']=='validation'],key=lambda r:r['step']);axs[bi,1].plot([r['step'] for r in rs],[r[branch+'_future_cosine'] for r in rs],marker='.',color=colors[seed],label=f'seed{seed}')
  baseline=next(r[branch+'_repeat_current_mse'] for r in points if r['split']=='validation');axs[bi,0].axhline(baseline,color='gray',ls=':',label='Repeat current val MSE');axs[bi,0].set_ylabel(branch+' future MSE');axs[bi,1].set_ylabel(branch+' validation future cosine')
  if repeat:axs[bi,1].axhline(repeat[branch]['future_cosine'],color='gray',ls=':',label='Repeat current, exact CPU tensor arithmetic')
 for ax in axs.flat:ax.set_xlabel('Optimizer updates');ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
 fig.suptitle('S-VAM: every measured point; train probe30 cases / val30 cases,10 episodes');fig.tight_layout();fig.savefig(folder/'svam_learning_raw.png',dpi=170);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 for i,b in enumerate(['semantic','geometry']):
  for seed in range(3):
   for split,style in [('train','--'),('validation','-')]:
    rs=sorted([r for r in points if r['seed']==seed and r['split']==split],key=lambda r:r['step']);axs[i].plot([r['step'] for r in rs],[r[b+'_mse'] for r in rs],style,marker='.',color=colors[seed],label=f'seed{seed} {split}')
  if repeat:axs[i].axhline(repeat[b]['all_time_MSE'],color='gray',ls=':',label='Repeat current val, all5 times')
  axs[i].set_xlabel('Optimizer updates');axs[i].set_ylabel(b+' all-time MSE');axs[i].legend(fontsize=8)
 fig.suptitle('Matched full training objective; fixed train probe30 / validation30 cases');fig.tight_layout();fig.savefig(folder/'svam_all_time_MSE_raw.png',dpi=170);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 for i,b in enumerate(['semantic','geometry']):
  for seed in range(3):
   rs=[r for r in updates if r['seed']==seed];axs[i].scatter([r['step'] for r in rs],[r[b+'_mse'] for r in rs],s=4,alpha=.3,label=f'seed{seed}')
  axs[i].set_title(b+' training objective, all5 times');axs[i].set_xlabel('Optimizer updates');axs[i].set_ylabel('Single-target MSE, every25 updates');axs[i].legend()
 fig.tight_layout();fig.savefig(folder/'svam_training_objective_raw.png',dpi=170);plt.close(fig)
 for mode in ['agra_cosmos','robustwam_cosmos']:
  fig,axs=plt.subplots(2,3,figsize=(14,7))
  for seed in range(3):
   rs=[r for r in training if r['mode']==mode and r['seed']==seed];vs=sorted([r for r in validation if r['mode']==mode and r['seed']==seed],key=lambda r:r['step'])
   for j,key in enumerate(['action_loss','video_loss','alignment_loss']):
    valid=[r for r in rs if r[key] is not None];axs[0,j].scatter([r['step'] for r in valid],[r[key] for r in valid],s=1,alpha=.18,color=colors[seed]);axs[0,j].set_title('train '+key)
    if key!='video_loss':axs[1,j].plot([r['step'] for r in vs],[r[key] for r in vs],marker='.',color=colors[seed],label=f'seed{seed}')
   if mode=='agra_cosmos':
    for key,style in [('alignment_current_cosine','-'),('alignment_future_cosine','--')]:axs[1,1].plot([r['step'] for r in vs],[r[key] for r in vs],style,marker='.',color=colors[seed],label=f'seed{seed} '+key.replace('alignment_',''))
   else:
    axs[1,1].plot([r['step'] for r in vs],[r['query_future_cosine'] for r in vs],marker='.',color=colors[seed],label=f'seed{seed} head')
    if seed==0:axs[1,1].plot([r['step'] for r in vs],[r['repeat_current_teacher_future_cosine'] for r in vs],ls=':',color='gray',label='repeat current')
  for ax in axs.flat:ax.set_xlabel('Action updates');ax.spines[['top','right']].set_visible(False)
  axs[1,0].set_title('validation action loss');axs[1,1].set_title('validation teacher readout cosine');axs[1,2].set_title('validation alignment loss');axs[1,1].legend(fontsize=7);axs[1,0].legend(fontsize=8)
  fig.suptitle(mode+': raw training points;142 fixed validation windows/71 episodes; validation video loss unavailable');fig.tight_layout();fig.savefig(folder/(mode+'_learning_raw.png'),dpi=170);plt.close(fig)

def report(s,points,validation):
 lines=['# Learning progress — recovered measurements, no new training',f'\nUpdated UTC {utc()}. All sources and unmodified raw points are indexed in learning/summary.json. No GPU checkpoint supplement was necessary for the recorded core target-learning curves.','\n## S-VAM optimization and sampling','\n8,000 means optimizer.step updates for **each** decoupler initialization. Both branches update on each step through their summed MSE. Batch1, accumulation1, AdamW LR1e-4 constant (no scheduler), weight decay1e-8, joint clip1. Each seed sees8,000 presentations of300 fixed generated-target clips: first200 clips27 times, last100 clips26 times (26.67 passes). There are271 unique train episodes, not8,000 independent demonstrations; validation30 clips come from10 separate episodes. Video/teachers are frozen and target noise trajectories are fixed. Validation never enters the optimizer.','\nHistorical evaluation checks30 fixed train cases and all30 validation cases. Training objective loss is separately logged every25 updates on its rotating single case and allfive RGB times. The figure below uses matched **future** train-probe/validation MSE and future repeat-current reference. All available raw points are plotted; no smoothed values replace them. Seed0 has no1500-point measurement; it is not imputed.','\n![S-VAM raw learning curves](figures/svam_learning_raw.png)','\n![S-VAM training objective](figures/svam_training_objective_raw.png)','\n## Fixed late-training comparisons','\n|seed|branch|interval|val future MSE start→end|relative reduction|cosine start→end|improved cases/30|improved episodes/10|\n|---:|---|---|---|---:|---|---:|---:|']
 for t in s['S_VAM']['tail_changes']:
  lines.append(f"|{t['seed']}|{t['branch']}|{t['start_step']}→{t['end_step']}|{t['validation_future_mse_start']:.5f}→{t['validation_future_mse_end']:.5f}|{t['relative_MSE_reduction_percent']:.2f}%|{t['future_cosine_start']:.5f}→{t['future_cosine_end']:.5f}|{t['improved_cases_out_of30']}|{t['improved_episodes_out_of10']}|")
 lines+=['\n**判断：尚无8,000步已充分或已平台化的证据。** 三个seed在6,000→8,000的语义验证MSE仍下降5.18%–9.12%，几何下降5.25%–6.80%，各分支覆盖9或10个验证episode；验证cos也上升。这是同一固定小型生成目标分布上的进展，不代表泛化控制收益。不能把这组结果写成已经收敛，也不因此自动启动续训。','\n![All-time matched objective](figures/svam_all_time_MSE_raw.png)','\nThe optimizer can fit the target and heldout target learning progresses. Step count alone establishes neither convergence nor a plateau. The fixed late intervals retain per-case and per-episode differences; frames/noise within an episode are not independent demonstrations. This narrow generated-target pool does not establish generalization to arbitrary futures. The repeat-current cosine/all-time MSE references are exact CPU arithmetic on existing saved target tensors; prediction curves remain original measured model outputs, without new inference. Current-time/per-camera prediction curves remain unavailable.','\n## Distillation and target-generation costs','\n|operation|actual Slurm jobs|sum active wall seconds|allocated GPU-hours|\n|---|---|---:|---:|']
 for key,z in s['cost'].items():
  if isinstance(z,dict) and 'jobs' in z:lines.append(f"|{key}|{','.join(r['job_id'] for r in z['jobs'])}|{z['sum_allocated_wall_seconds']}|{z['allocated_GPU_hours']:.4f}|")
 lines+=[f"\nThe330 saved generation records sum to{s['cost']['target_recorded_generation_seconds_sum']:.2f}s for sampling/first-hidden/native-trajectory checks/RGB conversion. This excludes teacher extraction, video encoding and setup. Retained-corpus production includes the first30-case native diagnostic job plus the two jobs that newly generated the remaining300cases; omitting the reused first30 would undercount cost. The earlier archived sampler-precision attempt is listed separately. A separate teacher-only stopwatch is unavailable. Decoder allocations include loading330 cached samples, validation and checkpoint I/O; optimization-only time is unavailable. Concurrent jobs are summed as GPU cost, not described as serial elapsed wall time. These costs are not the full v3 bill.",'\n## AGRA and Robust-WAM','\nEach curve belongs to the checkpoint lineage used in the completed formal comparison: the four reused seed0 pilots remain identified by their actual checkpoint paths; no unrelated pilot/formal curves are joined. Training action/video/alignment losses are separate. Validation is142 fixed windows/71 old episode-disjoint episodes. Robust `query_future_cosine` in old logs means the **auxiliary head output** after training-style noisy-GT-action validation, not all raw-query information. Different teachers and losses cannot be ranked by their numerical scale.','\n![AGRA learning](figures/agra_cosmos_learning_raw.png)','\n![Robust learning](figures/robustwam_cosmos_learning_raw.png)','\n|mode|seed|step|val action loss|val alignment loss|current cosine|future/head cosine|repeat-current cosine|\n|---|---:|---:|---:|---:|---:|---:|---:|']
 fmt=lambda x:'unavailable' if x is None else f'{x:.6f}'
 for x in validation:lines.append(f"|{x['mode']}|{x['seed']}|{x['step']}|{fmt(x['action_loss'])}|{fmt(x['alignment_loss'])}|{fmt(x['alignment_current_cosine'])}|{fmt(x['alignment_future_cosine'] if x['mode']=='agra_cosmos' else x['query_future_cosine'])}|{fmt(x['repeat_current_teacher_future_cosine'])}|")
 lines+=['\n**AGRA判断：** 2500→5000的三个seed验证对齐loss均继续下降约21%，当前cos约0.635→0.699、未来约0.581→0.682；有监督目标学习进展，尚无对齐平台证据。验证动作FM loss约0.0043基本持平且seed间方向混合，不能把教师拟合进展当成动作泛化改善。','\n**Robust判断：** 2500→5000验证动作loss仍下降约27%–35%，辅助头loss下降约2%–5.5%。因此动作适配和辅助目标均不能被称为已充分训练。辅助头cos仍低于repeat-current约0.908；这不代表原始query没有信息，也不自动支持增加训练时长就能改善OOD。V5不启动动作续训。','\nUnavailable historical curves: per-view decoupler/AGRA/Robust predictions, validation video FM loss, AGRA repeat-current and Robust temporal-delta trajectories. Existing v4 endpoint diagnostics retain their original sample/condition scope; they are not appended as if measured at intermediate checkpoints. No missing point is interpolated or labelled measured. The action FM implementation averages four action-noise copies per window; these are not four independent demonstrations.','\n## Sufficiency categories','\n- Training targets can be fit: supported by recorded optimizer and fixed train-probe losses.\n- Validation targets progress: supported by the actual raw points and fixed late comparisons.\n- Plateau reached: not established by8,000 alone; judge the late validation changes above.\n- Full control-training sufficiency: unresolved; all policies independently adapted their own action LoRA for5,000 updates, not full action-head retraining. AGRA/Robust jointly trained action adapters with video adapters; S-VAM froze its learned decouplers/video then trained fusion/action adapters. An intermediate saved checkpoint is not a separate frozen-video experiment requiring another fresh head.','\nCurrent and future features already exist in the native action interface. V5 does not modify the action head, precision, normalization, LoRA budget, teachers or losses. A small exploratory closed-loop intervention supplies a different kind of evidence than loss curves; its outputs remain separate from v3 formal results.']
 repeat=BASE/'learning/repeat_current_CPU.json'
 if repeat.exists():
  measured=json.load(open(repeat))['mean'];lines += ['\nAvailable repeat-current future cosine by camera (reference only; prediction camera curves unavailable):','\n|branch|external|wrist|\n|---|---:|---:|']
  for b,z in measured.items():lines.append('|%s|%.5f|%.5f|'%(b,z['future_external_cosine'],z['future_wrist_cosine']))
 lines.append('\nAGRA/Robust validation is only recorded at0/500/1000/2500/5000; lines join measured markers as visual guides, not additional measurements. A plateau in the final few hundred steps cannot be localized. Robust has38 zero auxiliary-loss updates per seed, all with no valid future targets; these are masked losses, not perfect predictions. Seelearning/masked_future_loss_counts.json.')
 (BASE/'learning_progress.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
