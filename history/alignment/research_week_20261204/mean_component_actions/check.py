"""Check time/view placement and unchanged future tokens on a CPU fixture."""
import json
import os
import torch
from .measure import HERE, current, make_variants
from v97_temporal_correspondence.objective import native_fields


def main():
    torch.manual_seed(121)
    for dtype,tolerance in [(torch.float32,2e-6),(torch.bfloat16,.025)]:
        x=torch.randn(1,784,8).to(dtype)
        ref=x.clone()
        t=current(ref)
        ramp=torch.linspace(-1,1,14)[:,None]*torch.linspace(-1,1,14)[None,:]
        t[:,:,0]+=2*ramp[None,:,:,None]
        t[:,:,1]+=3
        ref[:,392:]+=8
        v,q=make_variants(x,ref)
        assert set(v)=={'sham','mean','spatial_remainder','full_current'} and torch.equal(x,v['sham'])
        for r in v.values():
            assert torch.equal(r[:,392:],x[:,392:])
        assert q[1:].max()<tolerance
        dmean=(current(v['mean']).float()-current(x).float()).mean(dim=(1,3))
        assert dmean[:,0].abs().max()<tolerance and (dmean[:,1]-3).abs().max()<tolerance
        if dtype==torch.float32:
            torch.testing.assert_close(current(v['mean'])+current(v['spatial_remainder'])-current(x),current(ref),rtol=1e-6,atol=5e-7)
        zero,stats=make_variants(x,x)
        assert stats.eq(0).all() and all(torch.equal(z,x) for z in zero.values())
        assert native_fields(x).shape==(1,2,2,64,8)
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']+'.json')
    with out.open('x') as f:
        json.dump(dict(CPU_job=os.environ['SLURM_JOB_ID'],FP32_and_BF16_fixture=True,counts_as_policy_measurement=False),f)
    print(out,flush=True)


if __name__=='__main__':
    main()
