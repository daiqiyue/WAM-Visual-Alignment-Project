"""LR preservation plus a real nonzero-AdamW fixture replay, CPU only."""
import io
import json
from types import SimpleNamespace
import torch
from torch import nn
from v33.common import ROOT,write,now
from v34.verify_training import same_values
from .core import BASE,plan,make_optimizer
from v6.data import Windows
from .checkpoint import payload,load,cpu_copy


class TinyVideo(nn.Module):
    def __init__(self):
        super().__init__();self.base=nn.Linear(3,3).requires_grad_(False)
        self.lora_A=nn.Parameter(torch.randn(2,3));self.lora_B=nn.Parameter(torch.randn(3,2))


def fixture(interface):
    model=nn.Module();model.video=TinyVideo();model.action_model=nn.Module()
    model.action_model.native=nn.Linear(3,3)
    if interface=='learned32':
        model.action_model.predictor=nn.Linear(3,4);model.action_model.memory_projection=nn.Linear(4,3)
        model.state_heads=nn.Linear(4,3)
    else:model.action_model.bridge=nn.Linear(3,3)
    return SimpleNamespace(model=model,e=SimpleNamespace(transformer=model.video),initialization={'interface':interface})


def toy_update(rt,opt):
    opt.zero_grad(set_to_none=True)
    sum(p.square().sum() for p in rt.model.parameters() if p.requires_grad).backward();opt.step()


def main():
    p=plan();torch.set_num_threads(2);rows=[]
    train,val=Windows('train'),Windows('validation')
    assert len(train.episodes)==308 and len(val.episodes)==71
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    for data,key in [(train,'train_samples'),(val,'validation_samples')]:
        for index,expected in p[key].items():
            actual=data.spec(int(index))
            assert actual['episode_index']==expected['episode_index'] and actual['frame']==expected['frame'] and actual['task_index']==expected['task_index']
    for interface in p['interfaces']:
        rt=fixture(interface);opt,groups=make_optimizer(rt,interface)
        lrs={g['name']:g['lr'] for g in groups}
        assert lrs['native_head']==lrs['video_LoRA']==1e-5
        assert lrs.get('state_and_supervision',1e-4)==1e-4
        assert lrs.get('bridge',1e-5)==1e-5
        toy_update(rt,opt)
        assert len(opt.state)>0
        state=payload(rt,opt,1,{'updates':1},p,True)
        file=io.BytesIO();torch.save(state,file)
        toy_update(rt,opt);expected={n:v.detach().clone() for n,v in rt.model.named_parameters()}
        opt_expected=cpu_copy(opt.state_dict())
        fresh=fixture(interface);newopt,_=make_optimizer(fresh,interface)
        file.seek(0);load(file,fresh,p,newopt);toy_update(fresh,newopt)
        # Frozen fixture video-base is randomly rebuilt and intentionally outside
        # a trainable checkpoint; compare only trainables, as production C0 is locked.
        assert all(torch.equal(expected[n],v) for n,v in fresh.model.named_parameters() if v.requires_grad)
        assert same_values(opt_expected,cpu_copy(newopt.state_dict()))
        terminal=payload(fresh,newopt,2,{'updates':2},p,False);stream=io.BytesIO();torch.save(terminal,stream);stream.seek(0)
        try:load(stream,fresh,p,newopt)
        except AssertionError:pass
        else:raise AssertionError('Terminal weights incorrectly accepted as an exact optimizer resume')
        rows.append(dict(interface=interface,lr_groups=lrs,nonzero_AdamW_fixture_next_update_exact=True,terminal_resume_rejected=True))
    write(BASE/'CPU_preflight.json',dict(status='completed_CPU_fixture_and_data_contracts',utc=now(),
        plan_sha256=p['identity_sha256'],interfaces=rows,actual_policy_steps_executed=0,actual_dataset_window_specs_verified=True,train_episodes=308,validation_episodes=71,
        tiny_fixture_optimizer_steps_executed=6,new_rollouts=0,real_GPU_qualification_not_yet_executed=True))
    print('CPU LR groups and nonzero optimizer fixture replay passed',flush=True)

if __name__=='__main__':main()
