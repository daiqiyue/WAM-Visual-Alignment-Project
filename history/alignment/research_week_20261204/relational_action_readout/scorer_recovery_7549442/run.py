"""Apply one locked clean-only relation correction to the real action-expert K/V."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from native_kv_alignment_followup.segments import checked as native_plan
from native_kv_alignment_followup.training import restore
from native_kv_alignment_followup.update import CurrentTeacher
from research_week_20261204.bounded_visual_metric.objective import RelationalAlignment,profiles
from research_week_20261204.bounded_visual_metric.measure import read,save_csv,sha
from research_week_20261204.endpoint_visual_drift.measure import capture_start
from research_week_20261204.mean_component_actions.measure import current,replace_maps
from teacher_mean_alignment.calibrate import checked
from v3.evaluate import Policy
from v6.data import Windows
from v67_arps.utils import fingerprint
from v97_temporal_correspondence.objective import native_fields
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation

HERE=Path(__file__).resolve().parent


def modifications(metric,raw,teacher,task):
    take=np.flatnonzero(metric.tasks==task)
    bank=metric.student.raw_bank[take]
    orig=torch.stack([torch.stack([native_fields(raw[l,k])[:,0].mean(-2) for k in ('k','v')],dim=2)
                      for l in (4,5,6,7)],dim=2)
    assert orig.shape==(1,2,4,2,768)
    with torch.enable_grad(),torch.autocast('cuda',enabled=False):
        z=metric.student.encode(orig,task).detach().requires_grad_()
        tv=metric.teacher.encode(teacher,task).detach()
        before=profiles(z,bank)
        target=profiles(metric.teacher.bounded(tv),metric.teacher.bounded_bank[take])
        perm=np.arange(len(take))
        for stage in range(3):
            ix=np.flatnonzero(metric.phases[take]==stage)
            order=np.random.default_rng(4991+3*task+stage).permutation(ix)
            perm[order]=np.roll(order,1)
        assert np.all(perm!=np.arange(len(perm)))
        targets={'bounded_teacher':target,'shuffled_anchor':target[perm],
                 'raw_teacher':profiles(tv,metric.teacher.raw_bank[take])}
        step=(bank-z.detach()).norm(dim=1).median()*.1
        deltas={}
        for name,t in targets.items():
            g,=torch.autograd.grad(1-before@t,z,retain_graph=True)
            dz=-step*g.detach()/g.norm()
            parts=dz.reshape(2,-1)
            delta=torch.stack([parts[v]*metric.student.view_scales[v]*metric.student.scales[v] for v in range(2)]).reshape(2,4,2,768)
            deltas[name]=delta
    result={}
    for name,delta in deltas.items():
        replacements={}
        for (reader,kind),value in raw.items():
            diff=delta[:,reader-4,('k','v').index(kind)]
            arr=value.clone()
            current(arr).copy_(current(value).float()+diff[None,None,:,None])
            assert torch.equal(arr[:,392:],value[:,392:])
            replacements[reader,kind]=arr
        real=torch.stack([torch.stack([native_fields(replacements[l,k])[:,0].mean(-2) for k in ('k','v')],dim=2) for l in (4,5,6,7)],dim=2)
        realized=metric.student.encode(real,task)-z.detach()
        intended=torch.cat([(delta[v].reshape(-1)/metric.student.scales[v])/metric.student.view_scales[v] for v in range(2)])
        fraction=float(realized.norm()/step)
        direction=float(F.cosine_similarity(realized,intended.reshape(1,-1)))
        assert np.isfinite([fraction,direction]).all()
        result[name]=replacements,fraction,direction
    return result


@torch.no_grad()
def main():
    alloc=live_allocation();assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    lock=read(HERE/'locked.json');assert all(sha(f)==h for f,h in lock['sources'].items())
    out=HERE/('GPU_'+alloc['JobId']);out.mkdir()
    data=Windows('validation');cal=checked()
    metric=RelationalAlignment('cuda')
    enc=CurrentTeacher()
    rows=[]
    with TemporaryDirectory() as tmp:
        rt,opt=restore(Path(tmp)/'runtime',native_plan());del opt
        rt.model.eval()
        assert rt.teacher is None and rt.video_offset==0 and fingerprint(rt.model)==cal['common_initialization']['fingerprint']
        policy=Policy(rt)
        def act(obs):
            reset=policy.reset();assert reset['RNG_seed']==7 and policy.calls==0
            return policy.action(obs,7)
        for s in lock['windows']:
            eid=s['episode'];t=s['task'];frame=s['frame']
            assert eid not in metric.episodes
            table,frames=data.episode(eid)
            assert frame==(3*(len(table)-1))//8 and frame+8<=len(table)
            obs=CurrentObservation(frames['image'][frame].copy(),frames['wrist_image'][frame].copy(),
                np.asarray(table.iloc[frame]['observation.state'],dtype=np.float32).copy(),s['instruction'])
            with capture_start(rt.model.action_model) as (raw,cnt):
                original=act(obs)
            assert len(raw)==8 and set(cnt.values())=={4}
            with replace_maps(rt.model.action_model,raw,raw):sham=act(obs)
            assert np.array_equal(sham,original)
            item=dict(current=obs,episode_index=eid,current_index=frame)
            tmean=enc.current(item,data).mean(-2)
            old_prec=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=False
                choices=modifications(metric,raw,tmean,t)
            finally:torch.backends.cuda.matmul.allow_tf32=old_prec
            preds={'native':(original,0.,1.)}
            for name,(replacement,scale,direction) in choices.items():
                with replace_maps(rt.model.action_model,raw,replacement):
                    pred=act(obs)
                preds[name]=pred,scale,direction
            # Future expert controls are only read for scoring, after every candidate has acted.
            expert=np.stack(table['action'].iloc[frame:frame+8]).astype(float)
            assert expert.shape==(8,7) and np.isin(expert[:,6],[-1,1]).all()
            for name,(pred,scale,direction) in preds.items():
                assert pred.shape==(8,7) and np.isfinite(pred).all() and np.isin(pred[:,6],[-1,1]).all()
                error=np.abs(pred-expert)
                rows.append(dict(episode=eid,task=t,frame=frame,condition=name,MAE=float(error[:,:6].mean()),
                    translation=float(error[:,:3].mean()),rotation=float(error[:,3:6].mean()),grip_wrong=int(np.sum(error[:,6]>0)),
                    action_change=float(np.abs(pred[:,:6]-original[:,:6]).mean()),realized_norm_fraction=scale,direction_cosine=direction))
            if len(rows)%80==0:print('Scored clean validation windows',len(rows)//4,flush=True)
        assert fingerprint(rt.model)==cal['common_initialization']['fingerprint']
    assert len(rows)==284 and enc.clips==142 and len(lock['windows'])==71
    save_csv(out/'windows.csv',rows)
    metrics={}
    for name in preds:
        part=[r for r in rows if r['condition']==name]
        metrics[name]={k:float(np.mean([r[k] for r in part])) for k in ('MAE','translation','rotation','action_change','realized_norm_fraction','direction_cosine')}
        metrics[name]['grip_wrong']=sum(r['grip_wrong'] for r in part)
    passed=metrics['bounded_teacher']['MAE']<min(metrics[m]['MAE'] for m in ('native','shuffled_anchor'))
    (out/'completed.json').write_text(json.dumps(dict(locked=sha(HERE/'locked.json'),allocation=alloc,windows=71,sham_exact=71,
        all_future_tokens_exact=True,policy_updates=0,new_rollouts=0,metrics=metrics,passes=passed,results_sha256=sha(out/'windows.csv')),indent=2))
    print(metrics,passed,flush=True)


if __name__=='__main__':main()
