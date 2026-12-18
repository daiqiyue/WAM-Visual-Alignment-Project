"""Formal training: exact frozen pilot body, separate output namespace and config gate."""
from .common import *
import argparse,random,traceback,time,shutil
import numpy as np
import torch
from .methods import setup
from .data import ExpandedWindows
from .engine import optimizer_for,update,validate
from .checkpoint import save,load,rng,restore_rng


def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--updates',type=int,default=5000);p.add_argument('--weight',type=float,default=.1);p.add_argument('--seed',type=int,default=0);p.add_argument('--decoupler');p.add_argument('--resume');args=p.parse_args()
 assert (ROOT/'formal_config_v3.json').exists(),'Formal configuration must be locked after all single-seed settings'
 out=BASE/'outputs/formal_training'/args.mode/f'seed{args.seed}';out.mkdir(parents=True,exist_ok=True)
 assert not (out/'status.json').exists() or args.resume,'Refuse to overwrite an existing pilot without explicit resume'
 gate=BASE/'outputs/correctness'/args.mode/f'lambda{args.weight:g}/status.json'
 assert json.loads(gate.read_text())['status']=='completed','Small-sample correctness gate not passed'
 if args.mode=='svam_cosmos':assert args.decoupler and json.loads((BASE/'outputs/distillation/seed0/status.json').read_text())['heldout_improved']
 assert json.loads((BASE/'evidence/data_tests.json').read_text())['passed']
 assert json.loads((BASE/'evidence/correspondence_tests.json').read_text())['passed']
 assert json.loads((BASE/'evidence/evaluation_reset_tests.json').read_text())['passed']
 assert json.loads((BASE/'evidence/data_download.json').read_text())['verified']==1137
 status={'status':'running','mode':args.mode,'seed':args.seed,'job_id':os.environ.get('SLURM_JOB_ID'),'updates_completed':0,'planned_updates':args.updates,'alignment_weight':args.weight,'independent_C0_start':not bool(args.resume)};write(out/'status.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
  random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
  source=out/'source_snapshot';source.mkdir(exist_ok=True)
  for file in [BASE/name for name in ['common.py','runtime.py','data.py','methods.py','teachers.py','checkpoint.py','engine.py','train.py','formal_train.py']]+[ROOT/'dataset_split_v3.json',ROOT/'development_protocol_v3.json',ROOT/'final_protocol_v3.json']:
   destination=source/file.name
   if destination.exists():assert destination.read_bytes()==file.read_bytes(),'Training source changed across resume'
   else:shutil.copyfile(file,destination)
  runtime=setup(args.mode,out,args.seed,args.decoupler);status['GPU']=torch.cuda.get_device_name()
  optimizer=optimizer_for(runtime);data=ExpandedWindows('train');validation=ExpandedWindows('validation')
  step=0
  if args.resume:
   restored=load(Path(args.resume),runtime,optimizer);step=restored['step'];status['independent_C0_start']='resumes only own v3 C0-derived checkpoint'
   if restored.get('coverage'):
    data.coverage=set(restored['coverage']['windows']);data.episodes_used=set(restored['coverage']['episodes'])
  checkpoints=set([0,500,1000,2500,5000,args.updates])
  def validation_checkpoint(step):
   before=rng();metrics=validate(runtime,validation);restore_rng(before);write(out/f'validation_{step:05d}.json',metrics)
   with (out/'validation_curve.jsonl').open('a') as f:f.write(json.dumps({'step':step,'mean_action_loss':metrics['mean_action_loss'],'windows':metrics['windows'],'validation_episodes':metrics['unique_episodes']})+'\n')
   status['last_validation_step']=step;status['last_validation_action_loss']=metrics['mean_action_loss']
   runtime.reference_cache.clear()
  if step==0:
   save(out/'step_00000.pt',runtime,optimizer,0,data.coverage_report());validation_checkpoint(0)
  for index in range(step,args.updates):
   item=data.get(index);row=update(runtime,data,item,index,optimizer,args.weight,gradient_diagnostic=(index in [0,499,2499]))
   with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   status['updates_completed']=index+1
   if (index+1)%25==0:write(out/'status.json',status);print(json.dumps({k:v for k,v in row.items() if k!='diagnostics'}),flush=True)
   if (index+1)%250==0:
    save(out/'latest.pt',runtime,optimizer,index+1,data.coverage_report());write(out/'coverage.json',data.coverage_report())
   if index+1 in checkpoints:
    save(out/f'step_{index+1:05d}.pt',runtime,optimizer,index+1,data.coverage_report());validation_checkpoint(index+1)
  status['checkpoint_bytes']=save(out/'latest.pt',runtime,optimizer,args.updates,data.coverage_report())
  # Full next-update equivalence on unseen next sampler position, restored at advertised step.
  next_item=data.get(args.updates);expected=update(runtime,data,next_item,args.updates,optimizer,args.weight)
  reference={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
  load(out/'latest.pt',runtime,optimizer);actual=update(runtime,data,next_item,args.updates,optimizer,args.weight)
  error=max(float((p-reference[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad)
  assert error==0 and actual['action_loss']==expected['action_loss']
  load(out/'latest.pt',runtime,optimizer)
  status['resume_test']={'passed':True,'parameter_max_abs_difference':error,'loss_abs_difference':0,'next_sample':next_item['key']}
  # Coverage in the saved payload excludes the extra diagnostic update.
  payload=load(out/'latest.pt',runtime,optimizer);write(out/'coverage.json',payload['coverage'])
  status['actual_unique_training_episodes']=payload['coverage']['unique_episodes'];status['actual_unique_windows']=payload['coverage']['unique_windows']
  status['status']='completed'
 except Exception:status['status']='failed';status['error']=traceback.format_exc();raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
