"""Compare coordinates against the actual installed frozen teacher processor."""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import VJEPA2VideoProcessor
from .spatial import native_teacher_field,teacher_grid


def main():
    torch.set_num_threads(2);assert not torch.cuda.is_initialized()
    teacher=Path('/path/to/shared/assets/cosmos_visual_alignment/v67_arps/teacher')
    processor=VJEPA2VideoProcessor.from_pretrained(teacher,local_files_only=True)
    size=256;yy,xx=np.meshgrid(np.arange(size),np.arange(size),indexing='ij')
    image=np.stack([xx,yy,np.zeros_like(xx)],-1).astype(np.uint8)
    pixels=processor(videos=[np.stack([image]*4)],return_tensors='pt')['pixel_values_videos']
    assert tuple(pixels.shape)==(1,4,3,256,256)
    mean=torch.tensor(processor.image_mean)[None,None,:,None,None]
    std=torch.tensor(processor.image_std)[None,None,:,None,None]
    recovered=pixels*std+mean
    expected=torch.nn.functional.adaptive_avg_pool2d(recovered[:,0],(8,8))[0,:2].permute(1,2,0).reshape(64,2)
    # Native grid samples carry source-pixel-center coordinates, not array indices.
    native=(torch.arange(14).float()+.5)*256/14-.5
    yy,xx=torch.meshgrid(native,native,indexing='ij')
    field=torch.stack([xx/255,yy/255],-1)
    raw=torch.stack([torch.cat([field,field],dim=1)]*2,dim=0).reshape(1,784,2).requires_grad_()
    got=native_teacher_field(raw)
    errors=(got[0]-expected[None,None]).abs();maximum=float(errors.max())
    assert maximum<.005,(maximum,processor)
    # Independently tagged time/camera fields verify no camera/time swap.
    tags=torch.zeros(1,2,14,28,2)
    for t in range(2):
        for c in range(2):tags[0,t,:,14*c:14*(c+1),0]=t;tags[0,t,:,14*c:14*(c+1),1]=c
    mapped=native_teacher_field(tags.reshape(1,784,2))
    for t in range(2):
        for c in range(2):
            assert torch.allclose(mapped[0,t,c,:,0],torch.full((64,),float(t)),atol=1e-6)
            assert torch.allclose(mapped[0,t,c,:,1],torch.full((64,),float(c)),atol=1e-6)
    got.square().mean().backward();assert raw.grad is not None and bool(torch.isfinite(raw.grad).all()) and raw.grad.norm()>0
    result=dict(status='completed',actual_processor=str(type(processor)),resize=processor.size,crop=processor.crop_size,
        official_pixel_processing_vs_native_roi_max_abs=maximum,cameras_and_latent_times_correct=True,
        nonzero_finite_gradient_to_native_features=True,CUDA_initialized=torch.cuda.is_initialized(),policy_training_updates=0,
        scope='CPU loss-only mapping candidate; policy path unchanged; no new policy or robustness result')
    out=Path(__file__).with_name('spatial_cpu_completed.json');out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
