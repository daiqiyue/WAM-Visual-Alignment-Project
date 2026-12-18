"""Within-device zero-video-LoRA identity and latency diagnostic."""
from .common import *
import torch,time,numpy as np
from .methods import setup
from .data import ExpandedWindows
from src.runtime import LoRALinear

def main():
 out=BASE/'outputs/zero_video_LoRA_benchmark'/str(os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
 runtime=setup('continued_baseline',out,0,inference=True);runtime.model.eval().requires_grad_(False);current=ExpandedWindows('validation').get(0)['current']
 def sample():
  torch.cuda.synchronize();start=time.perf_counter();a=runtime.predict_action(current,81);torch.cuda.synchronize();return a,time.perf_counter()-start
 sample();wrapped=[sample() for _ in range(3)];modules=[]
 for name,child in list(runtime.e.transformer.named_modules()):
  if isinstance(child,LoRALinear):
   assert float(child.lora_B.abs().max())==0;parent=runtime.e.transformer.get_submodule(name.rsplit('.',1)[0]);leaf=name.rsplit('.',1)[1];modules.append((parent,leaf,child));setattr(parent,leaf,child.base)
 sample();unwrapped=[sample() for _ in range(3)]
 for parent,leaf,child in modules:setattr(parent,leaf,child)
 errors=[float(np.abs(a[0]-b[0]).max()) for a,b in zip(wrapped,unwrapped)];assert max(errors)==0
 write(out/'result.json',{'GPU':torch.cuda.get_device_name(),'zero_video_LoRA_vs_unwrapped_physical_action_max_abs':max(errors),'wrapped_seconds':[r[1] for r in wrapped],'unwrapped_seconds':[r[1] for r in unwrapped],'exact_native_equivalent_reference':True})
 print((out/'result.json').read_text())
if __name__=='__main__':main()
