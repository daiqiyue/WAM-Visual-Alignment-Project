"""Fit matched fourth-step adapters on real clean observations and verify deployment parity."""
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import torch
from research_week_20261204.joint_action_selection.extract import Extractor,RangeFile,CurrentObservation,ALIGN,sha,read
from research_week_20261204.joint_action_selection.model import distance,expert_controls
from research_week_20261204.denoising_visual_memory.run import memory,as_commands
from research_week_20261204.causal_approach.gate import save_csv
from v499_authorized_ice_evaluation.dispatch import live_allocation
from .model import WristAdapter,slots,target,align,control,sample,replay

HERE=Path(__file__).resolve().parent
W=HERE.parent
ARMS=('control','aligned','shuffled')

def dataset(smoke):
    schedule=read(W/'approach_motion_fit/clean_schedule.json')['windows']
    names={e['task_index']:e['instruction'] for e in read(ALIGN.parent/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    tasks=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    assets=read(W/'joint_action_selection/results/completed.json')['source']
    result=[]
    for task in range(1 if smoke else 10):
        path,=[Path(k) for k in assets if k.endswith(f'/task_{task}.npz')]
        assert sha(path)==assets[str(path)]
        with np.load(path) as d: archive=dict(d)
        windows=[w for w in schedule if w['task']==task]
        counts={True:0,False:0}
        with RangeFile(tasks[str(task)]['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as h5:
            for j,w in enumerate(windows):
                tr=w['split']=='train'
                if smoke and counts[tr]>= (6 if tr else 2):continue
                counts[tr]+=1
                ep,f,b=w['episode'],w['frame'],w['block']
                assert (ep,f,b,tr)==tuple(archive[k][j] for k in ('episode','frame','block','train'))
                demo=h5['data'][w['raw_demo']]
                state=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]].astype(np.float32)
                np.testing.assert_array_equal(state,archive['pose'][j])
                images=[np.ascontiguousarray(demo['obs/'+v][f][::-1,::-1]) for v in ('agentview_rgb','eye_in_hand_rgb')]
                result.append(dict(ob=CurrentObservation(*images,state,names[task]),seed=7+f//8,task=task,ep=ep,frame=f,block=b,train=tr,
                                   native=archive['draws'][j,0],expert=archive['expert'][j],original=demo['actions'][f:f+8]))
        print('read clean',task,counts,flush=True)
    return result

def objective(ext,adapter,record,arm,mem,cache,teacher,permutation):
    rt=ext.rt
    p,field=replay(rt,mem,cache,adapter)
    label=torch.as_tensor(record['expert'],dtype=torch.float32,device='cuda')
    action=control(p,label)
    visual=align(field,teacher if arm!='shuffled' else teacher[:,permutation][:,:,permutation])
    return p,action,visual

def gradnorm(loss,params):
    grads=torch.autograd.grad(loss,params,retain_graph=True)
    return float(sum(v.float().square().sum() for v in grads).sqrt())

def fixture(rt,record):
    ob,seed=record['ob'],record['seed']
    with torch.no_grad():
        mem=memory(rt,ob,seed)
        orig,c=sample(rt,mem,ob,seed,want_capture=True)
        native=as_commands(orig[0,:,:7].float().cpu().numpy(),rt.adapter.stats)
        np.testing.assert_array_equal(native,record['native'])
        np.testing.assert_array_equal(expert_controls(record['original'],rt.adapter.stats),record['expert'])
        return mem,orig,c

def evaluate(ext,models,records,permutation,step,check):
    rows=[]
    with torch.no_grad():
        for i,r in enumerate(records):
            mem,orig,cache=fixture(ext.rt,r);te=target(ext.teacher,r['ob'])
            natural=as_commands(orig[0,:,:7].float().cpu().numpy(),ext.rt.adapter.stats)
            basefield=torch.cat([m.index_select(1,slots(m.device)) for m in mem],dim=0)
            for arm in ('native',*ARMS):
                if arm=='native':p,field=orig,basefield
                else:
                    p,field=replay(ext.rt,mem,cache,models[arm])
                    if check or i%31==0:
                        deployed,_=sample(ext.rt,mem,r['ob'],r['seed'],models[arm])
                        torch.testing.assert_close(deployed,p,rtol=0,atol=0)
                raw=p[0,:,:7].float().cpu().numpy()
                cmd=as_commands(raw,ext.rt.adapter.stats);delta=np.abs(cmd-r['expert'])
                rows.append(dict(step=step,arm=arm,task=r['task'],episode=r['ep'],frame=r['frame'],block=r['block'],
                    joint=distance(cmd,r['expert']),translation=delta[:,:3].mean(),rotation=delta[:,3:6].mean(),grip=delta[:,6].mean(),
                    true_teacher_kl=float(align(field,te)),permuted_kl=float(align(field,te[:,permutation][:,:,permutation])),
                    command_change=distance(cmd,natural),changed_grip=int((cmd[:,6]!=natural[:,6]).sum())))
    return rows

def create():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1191)
        return WristAdapter().cuda()

def main(smoke):
    job=live_allocation()['JobId'];out=HERE/('GPU_'+job);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    examples=dataset(smoke);tr=[r for r in examples if r['train']];va=[r for r in examples if not r['train']]
    assert not set(r['ep'] for r in tr)&set(r['ep'] for r in va)
    if not smoke:assert (len(tr),len(va),len({r['ep'] for r in tr}),len({r['ep'] for r in va}))==(924,210,308,70)
    order=np.random.default_rng(1191);permutation=torch.as_tensor(np.random.default_rng(194).permutation(196),device='cuda')
    network={a:create() for a in ARMS};optim={a:torch.optim.AdamW(network[a].parameters(),lr=3e-4,weight_decay=.01,foreach=False) for a in ARMS}
    for a in ARMS:torch.testing.assert_close(network[a].down.weight,network['control'].down.weight,rtol=0,atol=0)
    with TemporaryDirectory() as temp:
        ext=Extractor(Path(temp)/'runtime');rt=ext.rt
        cal=[]
        first=order.permutation(len(tr))
        for n,i in enumerate(first[:(2 if smoke else 12)]):
            r=tr[i];mem,orig,cache=fixture(rt,r);te=target(ext.teacher,r['ob'])
            pred,action,aux=objective(ext,network['aligned'],r,'aligned',mem,cache,te,permutation)
            torch.testing.assert_close(pred,orig,rtol=0,atol=0)
            params=list(network['aligned'].parameters());g1=gradnorm(action,params);g2=gradnorm(aux,params)
            assert g1>0 and g2>0
            cal.append(dict(task=r['task'],episode=r['ep'],frame=r['frame'],action_grad=g1,aux_grad=g2))
        scale=.5*np.median([r['action_grad']/r['aux_grad'] for r in cal])
        save_csv(out/'calibration.csv',cal);print('measured loss weight',scale,flush=True)
        step=0;valid=[];checkpoints=[]
        with (out/'train.csv').open('w',newline='') as file:
            writer=None
            for epoch in range(1 if smoke else 2):
                for n,i in enumerate(first if epoch==0 else order.permutation(len(tr))):
                    r=tr[i];mem,orig,cache=fixture(rt,r);te=target(ext.teacher,r['ob'])
                    for a in ARMS:
                        pred,act,aux=objective(ext,network[a],r,a,mem,cache,te,permutation)
                        loss=act if a=='control' else act+scale*aux
                        assert torch.isfinite(loss)
                        (loss/3).backward()
                        row=dict(epoch=epoch+1,window=n+1,arm=a,episode=r['ep'],frame=r['frame'],action=float(act.detach()),aux=float(aux.detach()),weight=0 if a=='control' else scale)
                        if writer is None:writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)
                        if n%3==2:
                            norm=torch.nn.utils.clip_grad_norm_(network[a].parameters(),1.0,error_if_nonfinite=True)
                            assert norm>0;optim[a].step();optim[a].zero_grad(set_to_none=True)
                    if n%3==2:step+=1
                    if (n+1)%60==0:file.flush();print('action updates',step,flush=True)
                assert (n+1)%3==0
                path=out/f'checkpoint_{step}.pt'
                torch.save(dict(step=step,scale=scale,epoch=epoch+1,order_state=order.bit_generator.state,
                            adapters={a:network[a].state_dict() for a in ARMS},optim={a:optim[a].state_dict() for a in ARMS}),path)
                ck=torch.load(path,map_location='cuda',weights_only=False)
                for a in ARMS:
                    restored=create();restored.load_state_dict(ck['adapters'][a],strict=True)
                    for p,q in zip(restored.parameters(),network[a].parameters(),strict=True):torch.testing.assert_close(p,q,rtol=0,atol=0)
                    op=torch.optim.AdamW(restored.parameters(),lr=3e-4,weight_decay=.01,foreach=False);op.load_state_dict(ck['optim'][a])
                    for (p,v),(q,z) in zip(optim[a].state.items(),op.state.items(),strict=True):
                        for key in v:torch.testing.assert_close(v[key].cpu(),z[key].cpu(),rtol=0,atol=0)
                    network[a],optim[a]=restored,op
                checkpoints.append(dict(step=step,file=path.name,sha256=sha(path)))
                checks=va if smoke or epoch==1 else va[::3]
                valid+=evaluate(ext,network,checks,permutation,step,smoke)
                save_csv(out/'validation.csv',valid)
                print('checkpoint and deployment checked',step,len(checks),flush=True)
        ext.verify()
    (out/'completed.json').write_text(json.dumps(dict(smoke=smoke,step=step,training=len(tr),validation=len(va),weights=checkpoints,scale=scale,
        rows=sha(out/'validation.csv'),losses=sha(out/'train.csv'),protocol=sha(HERE/'protocol.md'),model=sha(HERE/'model.py')),indent=2))
if __name__=='__main__':main(sys.argv[1]=='smoke')
