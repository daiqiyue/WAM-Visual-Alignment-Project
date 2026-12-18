"""Create the immutable evaluation gate only from real completed checkpoints."""
from .common import *
from .formal_progress import main as progress
import argparse,subprocess

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--submit-evaluation',action='store_true');args=parser.parse_args()
 progress();config=json.loads((ROOT/'formal_config_v3.json').read_text());models=[]
 for mode in config['methods']:
  for seed in config['training_seeds']:
   reused=seed==0 and mode in config['reuse_seed0_H100_pilots'];folder=BASE/('outputs/pilot' if reused else 'outputs/formal_training')/mode/f'seed{seed}';path=folder/'status.json'
   if not path.exists():print('Not ready:',mode,seed);return
   status=json.loads(path.read_text())
   if status['status']!='completed' or status['updates_completed']!=5000 or not status['resume_test']['passed']:print('Not ready:',mode,seed,status['status'],status['updates_completed']);return
   assert 'H100' in status['GPU'];step=config['fixed_checkpoint_steps'][mode];checkpoint=folder/f'step_{step:05d}.pt';assert checkpoint.exists()
   models.append({'mode':mode,'training_seed':seed,'checkpoint':str(checkpoint.relative_to(ROOT)),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'selected_step':step,'actual_training_updates':5000,'reused_pilot':reused})
 for name,expected in config['source_sha256'].items():assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,'Formal training implementation changed'
 path=ROOT/'formal_training_complete_v3.json'
 if not path.exists():freeze(path,{'created_UTC':utc(),'formal_config':config['identity_sha256'],'models':models,'all21_completed':True,'C0_reference_checkpoint':'alignment/v3/outputs/formal_training/frozen_video_baseline/seed0/step_00000.pt','final_scores_not_used':True})
 print('All21 formal models are actually complete; final evaluation gate created')
 if args.submit_evaluation:
  smoke=BASE/'outputs/formal_evaluator_smoke/agra_cosmos/seed0/exposed_smoke_state_recording/status.json';tested=json.loads(smoke.read_text());assert tested['status']=='completed' and len(tested['results'])==4
  for relative,expected in tested['contract']['sources'].items():assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,'Evaluator smoke source is stale'
  names=['formal_evaluate.py','formal_render.py','formal_evaluate.sbatch','evaluate.py','complete_formal_training.py']
  sources={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in names};evaluation_lock=ROOT/'formal_evaluator_lock_v3.json'
  if evaluation_lock.exists():assert json.loads(evaluation_lock.read_text())['source_sha256']==sources
  else:freeze(evaluation_lock,{'created_UTC':utc(),'formal_config':config['identity_sha256'],'source_sha256':sources,'development_smoke':'4 exposed episodes completed; no final outcomes used','cases_per_model':149,'new_final_outcomes_before_lock':False})
  registry=BASE/'evidence/formal_evaluation_submissions.json';submitted=json.loads(registry.read_text()) if registry.exists() else {}
  reference={'mode':'frozen_video_baseline','training_seed':0,'checkpoint':'alignment/v3/outputs/formal_training/frozen_video_baseline/seed0/step_00000.pt','reference':True}
  for model in [*models,reference]:
   label='C0_reference' if model.get('reference') else model['mode'];key=label+'_seed'+str(model['training_seed'])
   if key in submitted:continue
   command=['sbatch','--parsable','--job-name','v3-formal-eval-'+key,str(BASE/'formal_evaluate.sbatch'),'--mode',model['mode'],'--training-seed',str(model['training_seed']),'--checkpoint',str(ROOT/model['checkpoint'])]
   if model.get('reference'):command.append('--C0-reference')
   job=subprocess.check_output(command,text=True).strip();submitted[key]={'job_id':job,'command':command,'status':'submitted_not_completed'};write(registry,submitted);print('SUBMITTED_FINAL',key,job)
if __name__=='__main__':main()
