"""Actual formal-cohort training evidence; submitted jobs never imply completion."""
from .common import *
from .report import csv_write

def main():
 config=json.loads((ROOT/'formal_config_v3.json').read_text());submissions=json.loads((BASE/'evidence/formal_submissions.json').read_text());rows=[]
 for mode in config['methods']:
  for seed in config['training_seeds']:
   reused=seed==0 and mode in config['reuse_seed0_H100_pilots'];folder=BASE/('outputs/pilot' if reused else 'outputs/formal_training')/mode/f'seed{seed}';path=folder/'status.json';status=json.loads(path.read_text()) if path.exists() else {};updates=status.get('updates_completed',0)
   history=folder/'updates.jsonl'
   if history.exists():
    with history.open('rb') as stream:stream.seek(max(0,history.stat().st_size-262144));lines=stream.read().decode().splitlines()
    for last in reversed(lines):
     try:updates=max(updates,json.loads(last)['step']);break
     except (ValueError,KeyError):continue  # partial concurrent write or first cut line
   phase='submitted_no_training_evidence' if not status else ('initializing_no_action_updates_yet' if updates==0 else status['status'])
   if status.get('status')=='completed':phase='completed_reused_pilot' if reused else ('completed5000' if updates==5000 else 'stage_completed_total5000_not_finished')
   coverage_path=folder/'coverage.json';coverage=json.loads(coverage_path.read_text()) if coverage_path.exists() else {};job=submissions.get(f'{mode}_seed{seed}',{}).get('job_id','')
   evaluation='not_run';evaluation_path=BASE/'outputs/formal_evaluation'/mode/f'seed{seed}/attempt0/status.json'
   if (ROOT/'formal_training_complete_v3.json').exists() and evaluation_path.exists():evaluation=json.loads(evaluation_path.read_text())['status']
   rows.append({'mode':mode,'training_seed':seed,'state':phase,'actual_action_updates':updates,'planned_action_updates':5000,'saved_coverage_episodes':coverage.get('unique_episodes',''),'saved_coverage_windows':coverage.get('unique_windows',''),'GPU':status.get('GPU',''),'job_id':status.get('job_id',job),'reused_completed_H100_pilot':reused,'selected_fixed_step':config['fixed_checkpoint_steps'][mode],'future_final_evaluation':evaluation})
 csv_write(ROOT/'formal_training_progress_v3.csv',rows)
 decoder=[]
 for seed in [0,1,2]:
  path=BASE/f'outputs/distillation/seed{seed}/status.json';status=json.loads(path.read_text()) if path.exists() else {};decoder.append({'seed':seed,'state':status.get('status','submitted_no_evidence'),'actual_updates':status.get('updates',0),'best_validation_future_mse_sum':status.get('best_validation_future_mse_sum','')})
 write(BASE/'evidence/formal_progress.json',{'updated_UTC':utc(),'models':rows,'decoders':decoder,'newly_completed_models':sum(r['state']=='completed5000' for r in rows),'reused_models':sum(r['reused_completed_H100_pilot'] for r in rows),'formal_final_evaluation_completed':(ROOT/'formal_results_v3.json').exists()})
 print('Formal models:',len(rows),'reused complete:',sum(r['reused_completed_H100_pilot'] for r in rows),'new full5000 complete:',sum(r['state']=='completed5000' for r in rows),'actual fresh action updates:',sum(r['actual_action_updates'] for r in rows if not r['reused_completed_H100_pilot']))
if __name__=='__main__':main()
