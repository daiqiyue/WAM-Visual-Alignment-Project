"""Matched exposed development cases; task-conditional intervals, no final scores."""
from .common import *
import csv
import numpy as np
from .report import csv_write

def main():
 rows=[];runs={}
 review_path=BASE/'outputs/failure_review/agent_reviews.json';reviews=json.loads(review_path.read_text())['cases'] if review_path.exists() else []
 for status_path in sorted((BASE/'outputs/evaluation').glob('*/*/status.json')):
  d=json.loads(status_path.read_text())
  if d['status']!='completed' or len(d.get('results',[]))!=20:continue
  label=d['mode']+'/'+status_path.parent.name;runs[label]=d
  for r in d['results']:
   rows.append({'run':label,'checkpoint_step':d.get('checkpoint_step',''),'suite':r['suite_v3'],'task':r['base_task_name'],'variant':r.get('name','clean_init0'),'category':r.get('category','clean'),'success':int(r['success']),'steps':r['steps'],'automatic_termination':r['termination_reason'],'semantic_failure_label':'not_applicable_success' if r['success'] else 'pending','semantic_label_source':'not reviewed; automatic timeout is not a semantic label','reset_verified':r['reset_and_all_chunk_seeds_verified']})
 for row in rows:
  match=next((r for r in reviews if r['run']==row['run'] and r['variant']==row['variant'] and row['suite']=='plus'),None)
  if match and not row['success']:row['semantic_failure_label']=match['semantic_label'];row['semantic_label_source']=match['source']+'; '+match['observation']
 csv_write(ROOT/'development_by_case_v3.csv',rows,['run','checkpoint_step','suite','task','variant','category','success','steps','automatic_termination','semantic_failure_label','semantic_label_source','reset_verified'])
 comparisons=[]
 pairs=[('svam_cosmos/step5000','svam_structure_control/step5000'),('robustwam_cosmos/step5000','robustwam_query_control/step5000'),('agra_cosmos/step5000','continued_baseline/step5000')]
 reference='frozen_video_baseline/C0_reference'
 pairs += [(label,reference) for label in runs if label!=reference]
 rng=np.random.default_rng(20261026)
 for a,b in pairs:
  if a not in runs or b not in runs:continue
  for suite in ['clean','plus']:
   def mapping(label):return {(r['task'],r['variant']):r['success'] for r in rows if r['run']==label and r['suite']==suite}
   first,second=mapping(a),mapping(b);assert first.keys()==second.keys();tasks=sorted({t for t,_ in first});assert len(tasks)==10
   differences=np.array([np.mean([first[key]-second[key] for key in first if key[0]==task]) for task in tasks]);samples=differences[rng.integers(0,len(tasks),size=(10000,len(tasks)))].mean(1)
   equal=all(first[k]==second[k] for k in first)
   comparisons.append({'first':a,'second':b,'suite':suite,'tasks':len(tasks),'training_seeds':1,'success_difference_percentage_points':float(differences.mean()*100),'conditional_task_bootstrap_low95_pp':'' if equal else float(np.quantile(samples,.025)*100),'conditional_task_bootstrap_high95_pp':'' if equal else float(np.quantile(samples,.975)*100),'first_only_success':sum(first[k] and not second[k] for k in first),'second_only_success':sum(second[k] and not first[k] for k in first),'interval_note':'zero discordances: empirical bootstrap degenerates, interval suppressed; equivalence/noninferiority not established' if equal else 'illustrative task bootstrap, conditional on observed variants and single seed; not a population guarantee','scope':'exposed subset; task bootstrap conditional on these variants and this seed; no multi-seed or general benchmark claim'})
 csv_write(ROOT/'development_paired_differences_v3.csv',comparisons,['first','second','suite','tasks','training_seeds','success_difference_percentage_points','conditional_task_bootstrap_low95_pp','conditional_task_bootstrap_high95_pp','first_only_success','second_only_success','interval_note','scope'])
 print('Actual complete development runs:',len(runs),'cases:',len(rows))
if __name__=='__main__':main()
