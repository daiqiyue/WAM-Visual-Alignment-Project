import json
from pathlib import Path
import torch
from ..spatial import native_teacher_field as reference
from .spatial import native_teacher_field


def main():
    torch.set_num_threads(2);torch.manual_seed(70);torch.use_deterministic_algorithms(True)
    x=torch.randn(2,784,17,requires_grad=True);z=x.detach().clone().requires_grad_()
    a,b=reference(x),native_teacher_field(z);probe=torch.randn_like(a)
    ga=torch.autograd.grad((a*probe).sum(),x)[0];gb=torch.autograd.grad((b*probe).sum(),z)[0]
    value_error=float((a-b).abs().max());gradient_error=float((ga-gb).abs().max())
    assert value_error<3e-6 and gradient_error<3e-6
    assert not torch.cuda.is_initialized()
    p=Path(__file__).with_name('cpu_completed.json');p.write_text(json.dumps(dict(status='completed',value_max_abs=value_error,gradient_max_abs=gradient_error,CUDA_initialized=False,scope='CPU equivalence only; CUDA deterministic gradient still to verify'),indent=2)+'\n')
    print(p.read_text(),flush=True)


if __name__=='__main__':main()
