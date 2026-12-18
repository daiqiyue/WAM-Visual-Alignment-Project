"""Frozen action-informed clean metrics on a common policy's archived physical starts."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.linalg import solve

from native_kv_weight_followup.segments import checked as initialization_plan
from native_kv_weight_followup.training import restore
from research_week_20261204.endpoint_visual_drift.measure import capture_start, fingerprint, live_allocation, Policy, native_fields
from research_week_20261204.first_action_sensitivity.analyze import STATE_FIELDS, trial
from research_week_20261204.mean_component_actions.measure import current_obs
from research_week_20261204.teacher_start_stability.measure import ArchivedStart, CurrentTeacher
from .measure import HERE, PRIOR, N, examples, normalized_gram, read, save_csv, sha


@torch.no_grad()
def main():
    job=live_allocation()['JobId'];assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    lock=read(HERE/'starts_plan.json');assert all(sha(p)==h for p,h in lock['sources'].items())
    plan=read(PRIOR/'plan.json');assert all(sha(p)==plan['sources'][p] for p in [plan['windows'],plan['statistics'],plan['features'],plan['readout']])
    w=HERE.parent;align=w.parent
    specs=read(align/'v110_key_selected_evaluation/evaluation_protocol.json')
    manifest=read(w/'research_manifest.json')['existing_fixed_experiment']
    records={r['case_id']:r for r in read(align/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    ids=[r['case_id'] for r in specs['cases']]
    assert len(records)==len(ids)==140 and {r['checkpoint_sha256'] for r in records.values()}=={manifest['common_initialization']['receipt']['sha256']}
    clean_samples=read(plan['windows'])['samples']
    ep=np.array([r['spec']['episode_index'] for r in clean_samples])
    ct=np.array([r['spec']['task_index'] for r in clean_samples])
    ph=np.array([r['phase']*(1 if i<N else 2) for i,r in enumerate(clean_samples)])
    y,_=examples(plan,clean_samples,ep,ct,ph);y=y.reshape(len(ep),48).astype(np.float64)
    teacher=CurrentTeacher()
    assert teacher.original.timeline.causal_clip(0,1)==(0,0,0,0)
    observed_t=[];observed_n=[];starts={}
    prior_inputs={r['case']:r for r in csv.DictReader((w/'endpoint_visual_drift/mean_none_GPU_7546507/archived_inputs.csv').open())}
    with TemporaryDirectory() as tmp:
        rt,opt=restore(Path(tmp)/'runtime',initialization_plan());del opt
        rt.model.eval();policy=Policy(rt);before=fingerprint(rt.model)
        assert before==manifest['common_initialization']['fingerprint'] and rt.teacher is None and rt.video_offset==0
        for i,s in enumerate(specs['cases']):
            cid=s['case_id'];row=records[cid];start=trial(row,dict(s,protocol=specs['identity_sha256']))
            obs=current_obs(row,start);starts[cid]=start
            # Archives from the independent policy have the same RGB and proprio, even when zip bytes differ.
            other=w.parent/'teacher_mean_alignment/evaluations/mean_none/development'
            if i%20==0:baseline=read(other/f'verified_shard{i//20}.json')['rows']
            other_obs=Path(baseline[i%20]['metadata']).with_name('first_current_before_guard.npz')
            assert baseline[i%20]['case_id']==cid and sha(other_obs)==prior_inputs[cid]['observation_sha256']
            with np.load(other_obs,allow_pickle=False) as f:
                for name,val in [('image',obs.image),('wrist_image',obs.wrist_image),('proprio',obs.proprio)]:np.testing.assert_array_equal(f[name],val)
                assert f['instruction'].item()==obs.instruction
            reset=policy.reset();assert reset['RNG_seed']==7 and policy.calls==0
            with capture_start(rt.model.action_model) as (kv,count):
                action=policy.action(obs,7)
            first=json.loads(Path(row['metadata']).with_name('action_trace.jsonl').open().readline())
            assert hashlib.sha256(action.tobytes()).hexdigest()==first['action_sha256'] and set(count.values())=={4}
            n=torch.stack([torch.stack([native_fields(kv[l,k])[:,0].mean(-2)[0] for k in ('k','v')],dim=1) for l in range(4,8)])
            observed_n.append(n.cpu().numpy())
            raw=teacher.current(dict(episode_index=i,current_index=0,current=obs),ArchivedStart(i,obs))
            observed_t.append(raw.mean(-2)[0].cpu().numpy())
            if (i+1)%20==0:print('Verified native actions and opening observations:',i+1,flush=True)
        assert fingerprint(rt.model)==before and teacher.clips==280
    with np.load(plan['features']) as f,np.load(plan['readout']) as fit:
        native=np.concatenate((f['native_mean'],np.array(observed_n))).transpose(0,2,1,3,4).reshape(len(ep)+len(ids),2,-1)
        teach=np.concatenate((f['teacher_mean'],np.array(observed_t)))
        tasks=np.concatenate((ct,[records[c]['task_index'] for c in ids]))
        grams={}
        for name,raw,kind in [('teacher',teach,'x'),('native',native,'y')]:
            parts=[]
            for v in range(2):
                prefix=f'view{v}_'
                x=(raw[:,v].astype(np.float64)-fit[prefix+'task_'+kind][tasks])/fit[prefix+kind+'_scale']
                parts.append(normalized_gram(x,N))
            grams[name]=sum(parts)/2
    perm=np.arange(N)
    for t in range(10):
        for h in range(3):
            g=np.flatnonzero((ct[:N]==t)&(ph[:N]==h))
            order=np.random.default_rng(lock['shuffle_seed']+3*t+h).permutation(g);perm[order]=np.roll(order,1)
    base=read(HERE/'plan.json')
    assert lock['shuffle_seed']==base['shuffle_seed'] and len(set(ep[:N])&set(ep[N:]))==0
    for name,source,labels in [('action_teacher','teacher',y[:N]),('action_native','native',y[:N]),('action_teacher_shuffled','teacher',y[perm])]:
        g=grams[source];center=labels.mean(0);coef=solve(g[:N,:N]+np.eye(N)*base['ridge'],labels-center,assume_a='pos')
        grams[name]=normalized_gram(g[:,:N]@coef+center,N)
    previous={r['method']:float(r['neighbor_MAE']) for r in csv.DictReader((HERE/'CPU_7548548/summary.csv').open())}
    index={c:len(ep)+i for i,c in enumerate(ids)};rows=[];metrics=[]
    for name,g in grams.items():
        def squared(i,j):return np.maximum(g[i,i]+g[j,j]-2*g[i,j],0.)
        errs=[]
        for i in range(N,len(ep)):
            bank=np.flatnonzero((ct[:N]==ct[i])&(ph[:N]==ph[i]))
            near=bank[np.argmin(squared(i,bank))]
            errs.append(np.abs(y[i]-y[near]).mean())
        assert abs(np.mean(errs)-previous[name])<1e-12
        for c in ids[20:]:
            r=records[c];own=f"clean_t{r['task_index']:02}_i{r['init_state_id']:02}"
            other,=[k for k in ids[:20] if k!=own and records[k]['task_index']==r['task_index']]
            assert all(starts[c][k]==starts[own][k] for k in STATE_FIELDS)
            direct,alt,sep=[np.sqrt(squared(index[a],index[b])) for a,b in [(c,own),(c,other),(own,other)]]
            assert sep>0
            rows.append(dict(method=name,case=c,task=r['task_index'],category=r['category'],correct=int(direct<alt),tie=int(direct==alt),
                             direct=direct,alternative=alt,clean_separation=sep,relative_drift=direct/sep,parent_success=r['success']))
        for category in sorted({r['category'] for r in rows}):
            sub=[r for r in rows if r['method']==name and r['category']==category]
            assert len(sub)==40
            metrics.append(dict(method=name,category=category,trials=40,correct=sum(r['correct'] for r in sub),ties=sum(r['tie'] for r in sub),
                                median_ratio=median(r['relative_drift'] for r in sub),median_separation=median(r['clean_separation'] for r in sub)))
    out=HERE/('starts_GPU_'+job);out.mkdir()
    save_csv(out/'cases.csv',rows);save_csv(out/'summary.csv',metrics)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'starts_plan.json'),clean_validation_MAE_reproduced=5,
        exact_common_checkpoint_first_actions=140,common_checkpoint_fingerprint=before,policy_updates=0,rollouts_added=0,
        assigned_GPU=job,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(metrics,flush=True)


if __name__=='__main__':main()
