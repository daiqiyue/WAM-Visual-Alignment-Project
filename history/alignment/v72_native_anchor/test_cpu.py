import json
import torch
from .core import labels,field_loss,BASE

def main():
    torch.use_deterministic_algorithms(True)
    c=torch.randn(1,2,3,5);f=torch.randn(1,2,2,3,5);v=torch.tensor([[True,True]])
    a,m=labels(c,f,v,'current');b,n=labels(c,f,v,'future')
    assert torch.equal(a[:,0],b[:,0]) and torch.equal(a[:,1],c) and torch.equal(b[:,1],f[:,0]) and torch.equal(m,n)
    p=b.clone().requires_grad_();x=field_loss(p,b,n);x.backward();assert torch.isfinite(p.grad).all()
    f[:,0]=float('nan');v[:,0]=False;b,n=labels(c,f,v,'future')
    p=torch.randn_like(b,requires_grad=True);x=field_loss(p,b,n);x.backward()
    assert torch.isfinite(x) and torch.isfinite(p.grad).all() and not bool(p.grad[:,1].count_nonzero())
    (BASE/'CPU_completed.json').write_text(json.dumps(dict(passed=True,CUDA=False,time_targets_exact=True,
        same_validity_mask_between_current_future=True,invalid_future_NaNs_excluded_before_loss=True),indent=2)+'\n')
    print('CPU target/mask/gradient checks passed')
if __name__=='__main__':main()
