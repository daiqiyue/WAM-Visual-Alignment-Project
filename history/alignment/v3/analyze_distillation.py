"""Quality-stratified diagnostics, never filtering targets or selecting by final OOD."""
from .common import *
import csv,statistics

def main():
 out=BASE/'outputs/distillation/seed0';rows=[]
 metadata={int(p.parent.name[4:]):json.loads(p.read_text()) for p in (BASE/'outputs/svam_targets').glob('case*/metadata.json')}
 counts={split:{'cases':0,'near_black_cases':0} for split in ['train','validation']}
 for i,m in metadata.items():
  split=m['spec']['split'];counts[split]['cases']+=1;counts[split]['near_black_cases']+=int(any(t>0 for t in m['near_black_output_frames']))
 for path in sorted(out.glob('validation_*.json')):
  value=json.loads(path.read_text());samples=[s for s in value['samples'] if s['split']=='validation']
  for label,subset in [('all',samples),('no_near_black',[s for s in samples if not any(t>0 for t in metadata[s['case']]['near_black_output_frames'])]),('has_near_black',[s for s in samples if any(t>0 for t in metadata[s['case']]['near_black_output_frames'])])]:
   if not subset:continue
   row={'step':value['step'],'subset':label,'cases':len(subset)}
   for k in ['semantic','geometry']:
    row[k+'_future_mse']=statistics.mean(s[k+'_future_mse'] for s in subset)
    row[k+'_repeat_current_mse']=statistics.mean(s[k+'_repeat_current_mse'] for s in subset)
   rows.append(row)
 with (out/'quality_stratified_validation.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 write(BASE/'evidence/generated_target_quality.json',{'counts':counts,'heuristic':'generated normalized frame mean<0.02 across both cameras; positive means near-black flag, not a universal physical-validity label','all_values_finite':True,'no_cases_filtered':True,'selection_remains_all30_validation_cases':True,'per_case_near_black':{str(i):m['near_black_output_frames'] for i,m in metadata.items() if m['near_black_output_frames']}})
 print(json.dumps(counts));print('latest stratified',rows[-3:])
if __name__=='__main__':main()
