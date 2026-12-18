"""Predetermined generated targets, same-trajectory features, bounded frozen cache."""
from .common import *
import argparse,gc,traceback,time
import numpy as np
import torch
from .runtime import V3Runtime
from .data import ExpandedWindows
from src.teachers import SVAMTeachers
from run_diagnostic import mp4
from PIL import Image,ImageDraw


def main():
 p=argparse.ArgumentParser();p.add_argument('--diagnostic-only',action='store_true');p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);args=p.parse_args()
 assert json.loads((BASE/'outputs/interface_audit/status.json').read_text())['status']=='completed'
 plan=json.loads((BASE/'svam_corpus_plan.json').read_text());out=BASE/'outputs/svam_targets';out.mkdir(parents=True,exist_ok=True)
 specs=[(i,s) for i,s in enumerate(plan['train'])]+[(300+i,s) for i,s in enumerate(plan['validation'])]
 if args.diagnostic_only:specs=specs[:30]
 specs=[(i,s) for i,s in specs if i%args.parts==args.part]
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'part':args.part,'planned':len(specs),'generated':0,'targets':0};write(out/f'status_part{args.part}_of{args.parts}.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.manual_seed(0);torch.cuda.manual_seed_all(0)
  runtime=V3Runtime(out/f'runtime{args.part}','frozen_video_baseline',action_update='lora');data={s:ExpandedWindows(s) for s in ['train','validation']}
  interface_hash=digest({'runtime_source':hashlib.sha256((BASE/'runtime.py').read_bytes()).hexdigest(),'C0':runtime.c0['identity_sha256'],'preprocess':'native-f32-pixels-and-timesteps','corpus':plan['identity_sha256'],'sampling_scope':'full_native_cuda_autocast_bfloat16'})
  for index,spec in specs:
   dest=out/f'case{index:04d}';dest.mkdir(parents=True,exist_ok=True)
   if (dest/'generated.pt').exists():
    old=torch.load(dest/'generated.pt',map_location='cpu',weights_only=False);assert old['interface_hash']==interface_hash and old['spec']==spec
    status['generated']+=1;continue
   item=data[spec['split']].at(spec);start=time.perf_counter()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    first,video,meta=runtime.sample_future_video(item['current'],spec['seed'],20)
   assert bool(torch.isfinite(video).all()),'Nonfinite generated video; retain failure, never cast NaNs into black targets'
   one,mapping=runtime.action_conditioning_pass(item['current'],spec['seed']);error=float((first-one[17]).abs().max());assert error==0
   rgb=(video[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy();current=runtime.adapter.image(item['current'])[None]
   assert rgb.shape==(5,224,448,3)
   identity={'C0':runtime.c0['identity_sha256'],'interface_hash':interface_hash,'spec':spec,'sample':item['key'],'current_rgb_sha256':hashlib.sha256(current.tobytes()).hexdigest(),'instruction':item['current'].instruction,'first_feature_sha256':hashlib.sha256(first.float().cpu().numpy().tobytes()).hexdigest(),'noise_and_sampling':meta,'first_vs20_feature_max_abs':error,'frozen_backbone_cache_only':True,'generation_seconds':time.perf_counter()-start,'sampling_precision':'full_native_cuda_autocast_bfloat16','generated_video_all_finite':True,'near_black_output_frames':[j for j in range(5) if float(video[0,j].mean())<.02]}
   temp=dest/'generated.partial';torch.save({**identity,'current':current,'generated':rgb,'first_feature':first.cpu().to(torch.bfloat16)},temp);temp.replace(dest/'generated.pt')
   mp4(dest/'prediction_vs_recorded.mp4',[np.concatenate([a,b],axis=1) for a,b in zip(rgb[1:],item['future_rgb'])],2)
   sheet=Image.new('RGB',(5*448,2*248),'white');draw=ImageDraw.Draw(sheet)
   reference=np.concatenate([current,item['future_rgb']])
   for j in range(5):
    sheet.paste(Image.fromarray(rgb[j]),(j*448,24));sheet.paste(Image.fromarray(reference[j]),(j*448,272));draw.text((j*448+2,4),f'generated +{j/10:.1f}s',fill='black');draw.text((j*448+2,252),'recorded reference, review only',fill='black')
   if index<30:sheet.save(dest/'contact_sheet.png')
   write(dest/'metadata.json',identity);status['generated']+=1;write(out/f'status_part{args.part}_of{args.parts}.json',status)
   print('GENERATED',index,item['key'],flush=True)
  del runtime;gc.collect();torch.cuda.empty_cache();teachers=SVAMTeachers(out/f'teacher_part{args.part}')
  for index,spec in specs:
   dest=out/f'case{index:04d}';payload=torch.load(dest/'generated.pt',map_location='cpu',weights_only=False)
   if (dest/'targets.pt').exists():status['targets']+=1;continue
   target=teachers.extract(payload['generated']);reference=teachers.extract(payload['current'])
   temp=dest/'targets.partial';torch.save({'targets':target,'reference':reference,'identity':{k:v for k,v in payload.items() if k not in ['generated','current','first_feature']},'target_source':'C0_generated_video_only','teacher_source_sha256':hashlib.sha256((ROOT/'alignment/src/teachers.py').read_bytes()).hexdigest()},temp);temp.replace(dest/'targets.pt')
   status['targets']+=1;write(out/f'status_part{args.part}_of{args.parts}.json',status)
  status['status']='completed'
 except Exception:status['status']='failed';status['error']=traceback.format_exc();raise
 finally:write(out/f'status_part{args.part}_of{args.parts}.json',status)
if __name__=='__main__':main()
