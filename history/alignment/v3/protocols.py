from .common import *
import ast
old=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero/benchmark'
classification=json.loads((source/'task_classification.json').read_text())['libero_10']
module=ast.parse((source/'libero_suite_task_map.py').read_text());mapping=ast.literal_eval(module.body[0].value)['libero_10']
assert len(classification)==len(mapping)==2519
excluded={r['id'] for key in ['development','formal_subset'] for r in old[key]}
new=[]
for base in [r['base_task_name'] for r in old['clean']]:
 for category in old['categories']:
  candidates=[r for r in classification if r['name'].startswith(base+'_') and r['category']==category and r['id'] not in excluded]
  candidates.sort(key=lambda r:digest(['final_v3_unseen_variant',r['id']]))
  assert len(candidates)>=2
  for r in candidates[:3]:
   assert mapping[r['id']-1]==r['name']
   new.append({**r,'base_task_name':base,'suite_index':r['id']-1,'policy_seed':7,'trials':1,'init_state_id':0})
assert len(new)==89 and not excluded.intersection(r['id'] for r in new)
clean=[{**r,'init_state_id':init,'role':'matched_init0_previously_exposed' if init==0 else 'new_clean_init'} for r in old['clean'] for init in [0,2,3,4,5,6]]
reset={'per_trial':'policy counter0, RNG7, action chunk index0, reference/feature caches cleared','per_chunk':'video_seed7+j, action_seed8+j','no_future_inputs':True,'slow_valid_failures_preserved':True}
freeze(ROOT/'development_protocol_v3.json',{'role':'exposed development only','clean':old['clean'],'plus':old['formal_subset'],'old_formal_now_development':True,'reset':reset,'closed_loop_candidate_limit':'C0 interface diagnostic plus at most two selected checkpoints per setting initially'})
freeze(ROOT/'final_protocol_v3.json',{'role':'locked before training; not used for parameter or checkpoint selection','source_commit':old['source_commit'],'clean':clean,'plus':new,'excluded_old_variant_ids':sorted(excluded),'reset':reset,'selection_rule':'up to3 per base/category, SHA256 final_v3_unseen_variant, no outcomes','shortage':'LIVING_ROOM_SCENE1 basket light has only2 unexposed variants;89 total, do not reuse an exposed variant','aggregation':'report pooled count and equal task/category-cell macro average because one cell has2 rather than3','scope':'Long visual-variant subset, not new tasks or full benchmark','paired_gap':'only clean init0 vs Plus init0; clean init0 is an exposed pairing reference','formal_seeds':[0,1,2],'initially_run':False})
print('FROZEN development30 exposed; final89 new Plus variants; clean50 new +10 matched references')
