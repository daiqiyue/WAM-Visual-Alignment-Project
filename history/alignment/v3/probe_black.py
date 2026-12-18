from .common import *
import torch,numpy as np
from .data import ExpandedWindows
from .runtime import V3Runtime

@torch.no_grad()
def main():
 out=BASE/'outputs/black_prediction_probe';out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 r=V3Runtime(out,'frozen_video_baseline',action_update='lora');plan=json.loads((BASE/'svam_corpus_plan.json').read_text());spec=plan['train'][9];item=ExpandedWindows('train').at(spec)
 prepared=r.prepare_current(item['current'],spec['seed'],20);z=prepared['z'];rows=[]
 velocity=(z-prepared['cond']).to(r.e.transformer.dtype)*prepared['mask']
 for i,t in enumerate(prepared['scheduler'].timesteps):
  sigma=prepared['scheduler'].sigmas[i].to(device='cuda',dtype=r.e.transformer.dtype).reshape(1)
  flow,_=r.forward_video(prepared,z,sigma,())
  rows.append({'step':i,'flow_finite':bool(torch.isfinite(flow).all()),'flow_abs_max':float(flow.abs().max()),'latent_finite_before':bool(torch.isfinite(z).all()),'latent_abs_max_before':float(z.abs().max())})
  flow=velocity+flow*(1-prepared['mask']);z=prepared['scheduler'].step(flow,t,z,return_dict=False)[0]
 video=r.e._decode_latents_to_video(z)
 report={'spec':spec,'GPU':torch.cuda.get_device_name(),'steps':rows,'v3_video_finite':bool(torch.isfinite(video).all()),'v3_video_min':float(video.nan_to_num().min()),'v3_video_max':float(video.nan_to_num().max()),'v3_future_all_zero':bool((video[:,1:]==0).all())}
 torch.save({'final_latents':z.cpu(),'decoded':video.cpu()},out/'v3_raw.pt')
 r.e.text_encoder.cuda();r.e._register_hook()
 inputs=r.model.backbone_interface.build_cosmos_inputs(images=[[r.adapter.image(item['current'])]],instructions=[item['current'].instruction])
 with torch.autocast('cuda',dtype=torch.bfloat16):
  _,native,_=r.e(prompts=[item['current'].instruction],videos=inputs['videos'],height=224,width=448,num_inference_steps=20,generator=torch.Generator(device='cuda').manual_seed(spec['seed']),num_frames_out=5,conditional_frame_timestep=float(r.adapter.config.framework.cosmos25.conditional_frame_timestep),return_pred_future_video=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  _,matched,_=r.sample_future_video(item['current'],spec['seed'],20)
 torch.save({'decoded':matched.cpu()},out/'full_autocast_raw.pt')
 report['native_full_autocast_video_max_abs']=float((native-matched).abs().max())
 for name,value in [('legacy_v3',video),('native',native),('full_autocast',matched)]:
  report[name+'_frame_means']=[float(f.nan_to_num().mean()) for f in value[0]]
  report[name+'_frame_finite']=[bool(torch.isfinite(f).all()) for f in value[0]]
 original=torch.load(BASE/'outputs/svam_targets/case0009/generated.pt',map_location='cpu',weights_only=False)['generated']
 report['original_saved_uint8_frame_means']=[float(f.mean()) for f in original]
 report.update(native_video_finite=bool(torch.isfinite(native).all()),native_future_all_zero=bool((native[:,1:]==0).all()),native_v3_max_abs=float((native-video).abs().nan_to_num().max()),same_nonfinite_pattern=bool(torch.equal(torch.isnan(native),torch.isnan(video))))
 torch.save({'decoded':native.cpu()},out/'native_raw.pt');write(out/'report.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
