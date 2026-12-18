from .common import *
import csv,collections,statistics,math
from v3.report import csv_write

def main():
 verify_v3();plan=json.loads((BASE/'plan.json').read_text());stats=list(csv.DictReader((ROOT/'formal_seed_statistics_v3.csv').open()));seeds=list(csv.DictReader((ROOT/'formal_by_seed_v3.csv').open()));comp=list(csv.DictReader((ROOT/'formal_credibility_checks_v3.csv').open()));review=list(csv.DictReader((BASE/'paired_case_review.csv').open()))
 def table(cols,rows):return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
 values=[]
 for s in seeds:values.append((s['method'],s['training_seed'] or 'reference once',s['clean_new_successes']+'/50',s['clean_paired_successes']+'/10',s['plus_successes']+'/89',f"{100*float(s['plus_task_category_macro_rate']):.2f}"))
 latency=[]
 for mode in [s['method'] for s in stats]:
  own=[r for r in seeds if r['method']==mode];latency.append((mode,f"{statistics.median(float(r['neural_chunk_median_seconds_latest_segment']) for r in own):.4f}",f"{max(int(r['torch_peak_allocated_bytes']) for r in own)/2**30:.2f}",'online DINOv2 + DA3 current reference' if mode.startswith('svam') else 'no teacher at execution'))
 text=['# Completed v3 findings — frozen historical results, v4 exposed diagnostics',
 '\nAll21 trained models completed5000 updates; all22 model/reference evaluations completed149 episodes each (3278 valid). The 18/22 snapshot is history. No v3 final rerun is needed. Existing policies/checkpoints/CSV/source manifests remain immutable. v3 final remains the historical test of the v3 locked configurations; it is exposed diagnostic data for every subsequent v4 modification.',
 '\n## Counts, splits and aggregation',
 '\nEvery trained setting has3 actual training seeds. Clean reports50 new initializations/seed;10 exposed init0 pairing references are separate. Plus has89 fixed Long visual variants/seed:29 light,30 background,30 noise. Micro is total successes/89; macro is the equally weighted mean of30 task/category cells, one light cell having2 rather than3 variants. Same task/variant repeated for3 training seeds does not create3 new independent tasks. C0 is one reference run, not3 fabricated seeds; its released weights saw libero_all. New post-training used LIBERO-10 only:308 train/71 episode-level validation,4861 unique training windows/model.',
 '\n'+table(['setting','seed','new clean','old paired clean','Plus micro counts','Plus macro %'],values),
 '\n## Predeclared matched comparisons and recorded sensitivity checks',
 '\n'+table(['method','control','macro delta pp','conditional95% pp','seed deltas pp','posthoc task p','posthoc Holm p'],[(r['method'],r['baseline'],f"{100*float(r['planned_macro_difference']):+.2f}",f"[{100*float(r['planned_conditional_bootstrap_low95']):+.2f},{100*float(r['planned_conditional_bootstrap_high95']):+.2f}]",'/'.join(f"{100*float(r[f'seed{i}_macro_difference']):+.2f}" for i in range(3)),r['supplemental_posthoc_task_signflip_two_sided_p'],r['supplemental_posthoc_Holm_p']) for r in comp]),
 '\nThe predeclared intervals resample10 matched task clusters, retaining all seed/variant cases. They condition on the selected seeds/variants and are not multiplicity-adjusted. The task sign-flip and six-comparison Holm checks were added after outcomes and assume null sign exchangeability; they are labelled supplemental, not substituted for the original result. AGRA vs continued has a limited positive signal, not a confirmed broad significant gain. Frozen is an additional declared comparison, not a replacement chosen because of its score. S-VAM and Robust have no clear extra benefit versus their structural controls.',
 '\n## Representation learning and control are different findings',
 '\nS-VAM generated-target semantic/geometry validation MSE0.24148/0.43979 beats repeat-current0.34576/0.70103. Current references, future tokens, and fusion affect the learned representation/action; this is existing evidence, not a new wiring result. Prior action ablations zeroed whole branches including current-time outputs, leaving future-only reliance unresolved. Robust auxiliary-head deployed cosine0.69293 is below repeat-current0.90780 and has cross-view cosine0.97477 vs teacher0.31339; raw query information and input/timestep distribution are still separate questions. The prior higher-LR four-sample experiment fit training inputs but harmed heldout/deployed prediction; v4 will not repeat it.',
 '\n## Costs and deployment scope',
 '\n'+table(['setting','median segment neural seconds /8 actions','Torch peak GiB','online teacher'],latency),
 '\nNeural timing includes current S-VAM teachers but excludes renderer/IPC/initialization; resumed evaluation timing covers its latest executed segment. It is not end-to-end simulator latency. Offline S-VAM generated330 targets (300 train clips/271 train episodes,30 clips/10 validation episodes), retained all near-black failures, and trained3 decoder initializations8000 steps each. These offline costs are additional to action training; target/teacher shards and source identities are in the existing cache manifest. Total v3 allocated GPU hours74.48:pilot/audit/development12.91, newly scheduled formal training17.81, final evaluation43.75, including setup/failures/recovery. Four seed0 pilots were reused and are accounted for in the first bucket, not counted twice.',
 '\n## Current diagnostic boundaries',
 '\nOnly fixed Long visual variants were tested. No full LIBERO-Plus, new-task, or original-paper full-configuration claim follows. All final failures were520-step limits; semantic failure stages require visual evidence. Agent-assisted reviews remain distinct from human confirmation. V4 uses existing final videos only for exposed case explanation; new model diagnostics use old development/episode-disjoint train-validation inputs, and no new loss is chosen on a fresh test claim.']
 (BASE/'concise_v3_findings.md').write_text('\n'.join(text)+'\n')
 discord=[r for r in review if r['review_kind']=='discordant'];counts={b:{'win':sum(r['baseline']==b and r['direction']=='AGRA_win' for r in discord),'loss':sum(r['baseline']==b and r['direction']=='AGRA_loss' for r in discord)} for b in ['continued_baseline','frozen_video_baseline']}
 raw=list(csv.DictReader((ROOT/'formal_by_case_v3.csv').open()));by=collections.defaultdict(list)
 for r in raw:
  if r['split']=='plus' and r['category']=='Background Textures' and r['method']!='C0_reference':by[r['variant']].append(int(r['success']))
 common21=[k for k,v in by.items() if len(v)==21 and not any(v)]
 write(BASE/'evidence/case_inventory.json',{'created_UTC':utc(),'discordant_counts':counts,'all_discordant_pairs':len(discord),'common_all7_same_seed_failures':70,'background_variants_failed_by_all21_models':common21,'total_background_variants':30,'fixed_visual_review_count':len(plan['case_review']['selected_cases']),'case_selection_before_visual_inspection':True,'no_new_policy_rollouts':True})
 old={
 'SVAM_generated_target_generalization':V3/'evidence/decoupler_heldout_interventions.json',
 'SVAM_whole_branch_action_interventions':V3/'outputs/post_training/svam_cosmos/step5000/representation_use.json',
 'Robust_auxiliary_head_deployed':V3/'outputs/robust_deployed_semantics/result.json',
 'Robust_prior_LR_negative_diagnostic':V3/'outputs/query_LR_calibration/result.json',
 'AGRA_teacher_static_baseline':V3/'evidence/AGRA_teacher_static_baseline.json'}
 write(BASE/'evidence/reused_diagnostics.json',{k:{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'status':'reused_completed_not_rerun'} for k,p in old.items()})
 print('v3 findings and all paired-case inventories written; discordant',counts,'common all21 variants',len(common21))
if __name__=='__main__':main()
