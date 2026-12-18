"""Audit saved learned weights/optimizer steps. Never constructs CUDA tensors."""
from collections import Counter
import json
import torch
from .prepare import ROOT,BASE,write,sha


def group(name):
    if name.startswith('action_model.native.'):
        return 'action_LoRA'
    if name.startswith('action_model.predictor.'):
        return 'predictor'
    if name.startswith('action_model.memory_projection.'):
        return 'memory_projection'
    if name.startswith('state_heads.'):
        return 'loss_only_heads'
    return 'video_LoRA'


def main():
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(4)
    plan=json.loads((BASE/'diagnostic_plan.json').read_text());out={}
    for a in ['none','current','future']:
        info=plan['models'][a];state=torch.load(info['checkpoint'],map_location='cpu',weights_only=False)
        assert state['step']==20000 and sha(info['checkpoint'])==info['sha256']
        old=torch.load(ROOT/f'alignment/v67_arps/outputs/{a}_qual16_attempt0/latest.pt',map_location='cpu',weights_only=False)
        p=state['parameters'];q=old['parameters'];assert p.keys()==q.keys()
        groups={}
        for name,v in p.items():
            g=groups.setdefault(group(name),dict(tensors=0,parameters=0,dtypes=Counter(),changed_since16=0,nonfinite=0,norm2=0.,difference2_since16=0.))
            g['tensors']+=1;g['parameters']+=v.numel();g['dtypes'][str(v.dtype)]+=1
            g['changed_since16']+=int(not torch.equal(v,q[name]));g['nonfinite']+=int(not torch.isfinite(v).all())
            g['norm2']+=float(v.double().square().sum());g['difference2_since16']+=float((v.double()-q[name].double()).square().sum())
        for g in groups.values():
            g['L2']=g.pop('norm2')**.5;g['delta_L2_since16']=g.pop('difference2_since16')**.5
        opt=state['optimizer'];steps=Counter(int(v['step']) for v in opt['state'].values())
        out[a]=dict(checkpoint_step=state['step'],checkpoint_sha256=info['sha256'],groups=groups,
            optimizer_state_steps=dict(steps),optimizer_groups=[{k:v for k,v in g.items() if k!='params'}|{'parameter_tensor_count':len(g['params'])} for g in opt['param_groups']],
            all_tensors_finite=all(g['nonfinite']==0 for g in groups.values()))
        print(a,json.dumps(out[a],ensure_ascii=False),flush=True)
        del state,old,p,q
    write(BASE/'weights_cpu_completed.json',dict(status='completed',models=out,CUDA_initialized=torch.cuda.is_initialized(),new_updates=0))


if __name__=='__main__':main()
