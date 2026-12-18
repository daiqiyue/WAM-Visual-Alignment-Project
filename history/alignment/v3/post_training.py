"""Fixed held-out policy interventions and optional full future-video diagnostics."""
from .common import *
import argparse,time
import numpy as np
import torch
from .methods import setup as common_setup,freeze_identity
from .data import ExpandedWindows
from run_diagnostic import mp4
from PIL import Image,ImageDraw

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--run-label',required=True);p.add_argument('--video',action='store_true');args=p.parse_args()
 out=BASE/'outputs/post_training'/args.mode/args.run_label;out.mkdir(parents=True,exist_ok=True)
 assert not (out/'status.json').exists(),'Do not overwrite a diagnostic attempt'
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'mode':args.mode,'checkpoint':args.checkpoint};write(out/'status.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
  if args.mode.startswith('svam_'):
   from .svam_factory import setup
  else:setup=common_setup
  runtime=setup(args.mode,out,0,inference=True);payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
  assert payload['identity']==freeze_identity(runtime)
  own=dict(runtime.model.named_parameters());expected={n for n,p0 in own.items() if p0.requires_grad or n.startswith('svam_decouplers.')};assert set(payload['parameters'])==expected
  with torch.no_grad():
   for n,v in payload['parameters'].items():own[n].copy_(v.to(own[n].device))
  for name in ['agra_projector','robust_alignment_head']:
   if hasattr(runtime.model,name):delattr(runtime.model,name)
  runtime.model.eval().requires_grad_(False);data=ExpandedWindows('validation');rows=[];reference_times=[];action_times=[]
  if args.mode.startswith('svam_'):
   original_extract=runtime.teacher.extract
   def timed_extract(rgb):
    torch.cuda.synchronize();start=time.perf_counter();value=original_extract(rgb);torch.cuda.synchronize();reference_times.append(time.perf_counter()-start);return value
   runtime.teacher.extract=timed_extract
  with torch.no_grad():
   for i in range(8):
    item=data.get(i*17);seed=900+i*17;torch.cuda.synchronize();start=time.perf_counter();baseline=runtime.predict_action(item['current'],seed);torch.cuda.synchronize();action_times.append(time.perf_counter()-start)
    def record(label,changed):
     difference=np.abs(baseline-changed)
     rows.append({'sample':item['key'],'intervention':label,'physical_action_max_abs':float(difference.max()),'physical_action_mean_abs':float(difference.mean()),'pose6_max_abs_mixed_position_rotation_units':float(difference[:,:6].max()),'gripper_decision_disagreements_out_of8':int(np.count_nonzero(baseline[:,6]!=changed[:,6]))})
    if args.mode.startswith('svam_'):
     original=runtime.adapt_policy_features
     for branch in ['semantic','geometry','both']:
      def ablate(features,current,branch=branch):
       predicted=runtime.model.svam_decouplers(features,runtime.svam_reference_features(current))
       predicted={k:torch.zeros_like(v) if branch in [k,'both'] else v for k,v in predicted.items()}
       return runtime.model.svam_fusion(features,predicted)
      runtime.adapt_policy_features=ablate;record('zero_'+branch,runtime.predict_action(item['current'],seed));runtime.adapt_policy_features=original
     runtime.adapt_policy_features=lambda features,current:features
     record('bypass_fusion',runtime.predict_action(item['current'],seed));runtime.adapt_policy_features=original
    if args.mode.startswith('robustwam_'):
     runtime.model.robust_queries.enabled=False;record('remove_future_queries',runtime.predict_action(item['current'],seed));runtime.model.robust_queries.enabled=True
    if runtime.video_trainable:
     tensors={n:p0 for n,p0 in runtime.e.transformer.named_parameters() if 'lora_B' in n};saved={n:p0.clone() for n,p0 in tensors.items()}
     for p0 in tensors.values():p0.zero_()
     record('disable_video_LoRA_keep_action',runtime.predict_action(item['current'],seed))
     for n,p0 in tensors.items():p0.copy_(saved[n])
  write(out/'representation_use.json',{'checkpoint_step':payload['step'],'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),'heldout_action_interventions':rows,'current_teacher_extraction_seconds':reference_times,'intact_first_observation_action_chunk_seconds':action_times,'timing_scope':'8 heldout observations; first occurrence includes prompt setup; teacher timing encloses current-only DINOv2/DA3 extraction and transfer','not_a_closed_loop_benefit':True})
  if args.video:
   plan=json.loads((BASE/'svam_corpus_plan.json').read_text());data_train=ExpandedWindows('train');video_rows=[]
   for i,spec in enumerate(plan['train'][:30]):
    item=data_train.at(spec);dest=out/f'video_case{i:02d}';dest.mkdir(exist_ok=True);start=time.perf_counter()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):first,video,meta=runtime.sample_future_video(item['current'],spec['seed'],20)
    assert torch.isfinite(video).all();rgb=(video[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy();current=runtime.adapter.image(item['current'])[None];reference=np.concatenate([current,item['future_rgb']])
    mp4(dest/'generated_vs_recorded.mp4',[np.concatenate([a,b],axis=1) for a,b in zip(rgb,reference)],2)
    sheet=Image.new('RGB',(5*448,2*248),'white');draw=ImageDraw.Draw(sheet)
    for j in range(5):
     sheet.paste(Image.fromarray(rgb[j]),(j*448,24));sheet.paste(Image.fromarray(reference[j]),(j*448,272));draw.text((j*448+2,4),f'generated RGB offset {j*2}',fill='black');draw.text((j*448+2,252),'recorded, review only',fill='black')
    sheet.save(dest/'contact_sheet.png');row={'case':i,'sample':item['key'],'seed':spec['seed'],'all_finite':True,'near_black_output_frames':[j for j in range(5) if float(video[0,j].mean())<.02],'generated_motion_MAE':float(np.abs(rgb[-1].astype(float)-rgb[0]).mean()),'recorded_motion_MAE':float(np.abs(reference[-1].astype(float)-reference[0]).mean()),'seconds':time.perf_counter()-start,'sampling':meta};video_rows.append(row)
    motion_protocol=json.loads((ROOT/'motion_diagnostic_protocol_v3.json').read_text())
    write(out/'video_quality.json',{'cases':video_rows,'all30_predeclared_cases_kept':True,'primary_motion_cases':[r['case'] for r in motion_protocol['primary_cases']],'motion_protocol_identity':motion_protocol['identity_sha256'],'future_unconditioned_on_GT_actions':True,'not_motion_accuracy_or_control_success':True})
  status.update({'status':'completed','checkpoint_step':payload['step'],'GPU':torch.cuda.get_device_name(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
 except Exception:
  import traceback
  status.update({'status':'failed','error':traceback.format_exc()});raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
