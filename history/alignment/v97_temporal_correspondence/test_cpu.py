"""Coordinate, camera/time ordering, teacher-stopgrad and baseline fixtures."""
import os
from pathlib import Path
import torch
from v33.common import write, now
from .objective import native_fields, relations, bidirectional_KL, temporal_loss


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4);torch.manual_seed(97000)
    grid = torch.zeros(2,2,14,2,14,4)
    for t in range(2):
        for v in range(2):
            for y in range(14):
                for x in range(14):grid[:,t,y,v,x]=torch.tensor([t,v,(y+.5)/14,(x+.5)/14])
    result=native_fields(grid.reshape(2,784,4))
    u=(18+256*(torch.arange(8)+.5)/8)/292
    yy,xx=torch.meshgrid(u,u,indexing='ij')
    for t in range(2):
        for v in range(2):
            expect=torch.stack([torch.full_like(yy,t),torch.full_like(yy,v),yy,xx],-1).reshape(64,4)
            assert torch.allclose(result[:,t,v],expect[None],atol=2e-7,rtol=1e-6)
    memory=torch.randn(2,784,16,requires_grad=True)
    teacher=torch.randn(2,2,64,12,requires_grad=True);future=torch.randn_like(teacher,requires_grad=True)
    loss=temporal_loss(memory,teacher,future,torch.tensor([True,False]))
    loss.backward();assert float(memory.grad[0].norm())>0 and float(memory.grad[1].norm())==0
    assert teacher.grad is future.grad is None
    relation=relations(teacher.detach(),future.detach())
    assert abs(float(bidirectional_KL(relation,relation)))<1e-7
    assert float(bidirectional_KL(relation,relation.flip(-1)))>.01
    # Channel coordinate changes that preserve geometry should not change targets.
    assert torch.allclose(relations(teacher.detach(),future.detach()),relations(teacher.detach()*3+7,future.detach()*3-11),atol=2e-6)
    zero=temporal_loss(memory,teacher,future,torch.tensor([False,False]))
    assert float(zero)==0 and torch.isfinite(zero)
    write(Path(__file__).parent/'CPU_completed.json',dict(status='completed_CPU_coordinate_and_loss_fixtures',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),nominal_crop_centers_correct=True,actual_time_camera_column_order_correct=True,teacher_stop_gradient=True,validity_mask_checked=True,identity_KL_zero=True,shuffled_targets_nonzero=True,full_C0_GPU='not run',optimizer_updates=0,new_rollouts=0))
    print('CPU_CORRESPONDENCE_PASSED',flush=True)


if __name__=='__main__':main()
