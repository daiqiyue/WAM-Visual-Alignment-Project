"""Small meaningful CPU tests; never constructs a video model."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from .augmentation import augment_current
from .consistency import memory_consistency

@dataclass(frozen=True)
class Observation:
    image:np.ndarray
    wrist_image:np.ndarray
    proprio:np.ndarray
    instruction:str

def main():
    torch.set_num_threads(2)
    rgb=np.arange(32*32*3,dtype=np.uint16).reshape(32,32,3).astype(np.uint8)
    current=Observation(rgb,rgb[::-1].copy(),np.arange(8),'fixed task')
    before=rgb.copy();np.random.seed(17);state=np.random.get_state()
    a,metadata=augment_current(current,90);b,_=augment_current(current,90)
    after=np.random.get_state()
    assert all(np.array_equal(x,y) for x,y in zip(state,after))
    assert np.array_equal(a.image,b.image) and np.array_equal(a.wrist_image,b.wrist_image)
    assert not np.array_equal(a.image,current.image) and np.array_equal(rgb,before)
    assert a.proprio is current.proprio and a.instruction==current.instruction
    assert a.image.shape==rgb.shape and a.image.dtype==np.uint8
    teacher=torch.ones(1,784,2048,requires_grad=True)
    student=torch.full_like(teacher,2,requires_grad=True)
    loss=memory_consistency([student]*8,[teacher]*8)
    assert float(loss)==1
    loss.backward();assert teacher.grad is None and student.grad.norm()>0
    assert float(memory_consistency([teacher]*8,[teacher]*8))==0
    result=dict(passed=True,tests=['local_RNG_does_not_consume_global_numpy',
        'reproducible_nontrivial_RGB_only_no_inplace_mutation',
        'relative_MSE_exact_and_target_stop_gradient','identity_memory_loss_exact_zero'],
        CUDA_model_execution=False,augmentation=metadata)
    out=Path(__file__).resolve().parent/'evidence';out.mkdir(exist_ok=True)
    (out/'cpu_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
