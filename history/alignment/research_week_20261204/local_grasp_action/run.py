"""Transfer a frozen local teacher's position into the exact first action reader."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch.nn import functional as F
from v3.evaluate import Policy
from wrappers.models import CurrentObservation
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.local_grasp_likelihood.geometry import descriptors,project,predict,sample_grid
from research_week_20261204.local_grasp_likelihood.run import Extractor,clean_source,read,sha,save_csv

HERE=Path(__file__).resolve().parent
LOCAL=HERE.parent/'local_grasp_likelihood'
ALIGN=HERE.parents[1]

def intervene(memory, matrix, p, pose, cal, teacher):
    def tensor(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=memory.device)
    pts=np.asarray(p['points'])
    coordinates=tensor((pts[:,:2]-pts[40,:2])*100)
    prior=tensor(np.log(p['prior']))
    scale=tensor(p['memory']['scale']);weights=tensor(p['memory']['weights'])
    samplers=[]
    for view in ('external','wrist'):
        uv,valid=project(pts,pose,cal,view)
        samplers.append(tensor(sample_grid(np.eye(196).reshape(14,14,196),uv,valid)))
    def native_position(current):
        field=current.reshape(14,2,14,2048).permute(1,0,2,3)
        grid=(F.layer_norm(field,(2048,))@matrix).reshape(2,196,32)
        x=[]
        for v,weights_xy in enumerate(samplers):
            x.append(weights_xy@grid[v])
        x=torch.cat(x,dim=1)
        prob=torch.softmax(prior+((x-x.mean(0))/scale)@weights,dim=0)
        return prob@coordinates
    native=memory[0,:392].detach().float()
    with torch.enable_grad(),torch.autocast('cuda',enabled=False):
        x=native.detach().requires_grad_()
        position=native_position(x)
        jac=torch.stack([torch.autograd.grad(v,x,retain_graph=True)[0].flatten() for v in position])
    with torch.no_grad():
        position=position.detach()
        jjt=jac@jac.T
        system=jjt+torch.eye(2,device=memory.device)*max(float(jjt.diag().mean())*.001,1e-12)
        def move(target):
            goal=tensor((target-pts[40,:2])*100)
            diff=jac.T@torch.linalg.solve(system,.5*(goal-position))
            return diff,goal
        norm_budget=native.norm()*.01
        delta,target=move(teacher['dino'])
        delta=delta*torch.clamp(norm_budget/delta.norm().clamp_min(1e-12),max=1.)
        wrong,_=move(teacher['dino_shuffled']);dw=wrong.norm()
        assert dw>0 or delta.norm()==0
        wrong=wrong*(delta.norm()/dw.clamp_min(1e-12))
        results={}
        for m,step in [('dino',delta),('dino_shuffled',wrong)]:
            updated=memory.clone()
            updated[0,:392]=(native+step.reshape_as(native)).to(memory.dtype)
            assert torch.equal(memory[:,392:],updated[:,392:])
            after=native_position(updated[0,:392].float())
            ch=updated[0,:392].float()-native
            results[m]=dict(memory=updated,fp32_relative=float(step.norm()/native.norm()),
                relative=float(ch.norm()/native.norm()),nonzero=float((ch!=0).float().mean()),
                prior_error_cm=float((target-position).norm()),after_error_cm=float((target-after).norm()))
        assert abs(results['dino']['fp32_relative']-results['dino_shuffled']['fp32_relative'])<1e-7
        return results,position.cpu().numpy()

def actual_action(policy,obs,original=None,replacement=None):
    capture=[]
    def reader(module,args,kwargs):
        raw=kwargs['encoder_hidden_states']
        if original is not None:assert torch.equal(raw,original)
        capture.append(raw.detach())
        if replacement is not None:return args,dict(kwargs,encoder_hidden_states=replacement)
    handle=policy.runtime.model.action_model.native.model.transformer_blocks[0].register_forward_pre_hook(reader,with_kwargs=True)
    try:
        policy.reset();a=policy.action(obs,7)
    finally:handle.remove()
    assert len(capture)==4 and all(torch.equal(capture[0],v) for v in capture)
    return a,capture[0]

def main():
    cfg=read(HERE/'lock.json');assert all(sha(f)==h for f,h in cfg['sources'].items())
    for name,job in [('validation','7549991'),('plus',os.environ['QUALIFIED_PLUS_JOB'])]:
        r=read(LOCAL/('GPU_'+job)/'completed.json')
        assert r['stage']==name and 'dino' in r['qualified'] and r['lock']==sha(LOCAL/'lock.json')
    alloc=live_allocation();out=HERE/('GPU_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    tasks,_,old,cal=clean_source()
    params=read(LOCAL/'GPU_7549991/clean_readout.json')
    original=read(ALIGN/'v318_original_grasp_events/plan.json')['tasks']
    rows=[]
    with TemporaryDirectory() as tmp,torch.no_grad():
        extr=Extractor(Path(tmp)/'runtime'); policy=Policy(extr.rt)
        for t in range(10):
            f,=(ALIGN/'v320_contact_lead_visual_probe').glob(f'CPU_*_t{t}/completed.json');source=read(f)
            assert sha(source['archive'])==source['archive_sha256']
            records={r['episode']:r for r in original[str(t)]['records']}
            p=params[str(t)];geom=cal[tasks[t]]['geometry'];pts=np.asarray(p['points'])
            with np.load(source['archive']) as a:imgs,states=a['rgb'],a['states']
            for i,r in enumerate(old[str(t)]):
                s=r['sample']
                if s['split']!='validation':continue
                pose=states[i];obs=CurrentObservation(imgs[i,0],imgs[i,1],pose,tasks[t])
                act,mem=actual_action(policy,obs)
                sham,_=actual_action(policy,obs,mem,mem);assert np.array_equal(sham,act)
                tt=teacher_grid(extr.teacher,obs,extr.dino_proj)@extr.dino_out
                x=F.layer_norm(mem.reshape(1,2,14,2,14,2048)[0,0].permute(1,0,2,3).float(),(2048,))@extr.memory_proj
                feat,_=descriptors({'memory':x.cpu().numpy(),'dino':tt.reshape(2,14,14,32).cpu().numpy()},pose,geom,pts)
                tpos={m:predict(feat['dino'],p['prior'],p[m])@pts[:,:2] for m in ('dino','dino_shuffled')}
                expected=(predict(feat['memory'],p['prior'],p['memory'])@pts[:,:2]-pts[40,:2])*100
                corrections,computed=intervene(mem,extr.memory_proj,p,pose,geom,tpos)
                np.testing.assert_allclose(computed,expected,rtol=1e-4,atol=.001)
                preds={'native':act}
                for m,upd in corrections.items():
                    preds[m],_=actual_action(policy,obs,mem,upd['memory'])
                record=records[s['episode']];path=ALIGN.parent/record['source_input'];assert sha(path)==record['source_input_sha256']
                with np.load(path) as a:
                    wanted=np.arange(s['frame'],s['frame']+4);ix=np.searchsorted(a['raw_frames'],wanted)
                    assert np.array_equal(a['raw_frames'][ix],wanted);expert=a['expert_actions'][ix,:6]
                for m,cmd in preds.items():
                    err=np.abs(cmd[:4,:6]-expert);baseline=corrections['dino']['prior_error_cm']
                    meta=dict(fp32_relative=0.,relative=0.,nonzero=0.,prior_error_cm=baseline,after_error_cm=baseline) if m=='native' else {k:v for k,v in corrections[m].items() if k!='memory'}
                    rows.append(dict(method=m,task=t,episode=s['episode'],memory_dtype=str(mem.dtype),translation=err[:,:3].mean(),rotation=err[:,3:].mean(),
                        mae=err.mean(),action_change=np.abs(cmd[:4,:6]-act[:4,:6]).mean(),**meta))
            print('Scored task',t,flush=True)
        extr.verify()
    assert len(rows)==210
    save_csv(out/'cases.csv',rows)
    avg={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in ('translation','rotation','mae','relative','nonzero','prior_error_cm','after_error_cm','action_change')} for m in preds}
    passed=avg['dino']['translation']<min(avg[m]['translation'] for m in ('native','dino_shuffled'))
    (out/'completed.json').write_text(json.dumps(dict(averages=avg,passes=passed,validation_episodes=70,
        sham_exact=70,policy_updates=0,new_rollouts=0,source=sha(HERE/'lock.json'),cases_sha256=sha(out/'cases.csv')),indent=2))
    print(avg,passed,flush=True)
if __name__=='__main__':main()
