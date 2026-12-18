"""Test wrist object identity against another real visible object, without geometry."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest,now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v204_local_foreground_alignment.fit import score_fit,weight_by_episode
from v209_temporal_foreground_correspondence import accounting_recovery,data,fit


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'


def freeze():
    previous=data.BASE/'verified.json'
    r=read(previous)
    allocation=read(data.BASE/'recovery_accounting.json')
    recovery=read(data.BASE/'recovery_submission.json')
    slurm_done(recovery['replacement_cpu'])
    p=data.checked()
    assert r['plan']==p['identity_sha256'] and r['original_clean_only']
    assert allocation['array']==r['job']
    inputs=(Path(__file__),BASE/'AUDIT_CPU.sbatch',data.PLAN,previous,
            data.BASE/'recovery_accounting.json',Path(fit.__file__))
    left,right=(r['by_camera'][str(i)]['paired_against_combined']['geometry']['difference'] for i in (0,1))
    assert left<0<right
    model=dict(utc=now(),block='native first read, current wrist visual feature only',original_clean_only=True,
               feature_job=r['job'],array_task_geometry_excluded=True,coefficient='episode-balanced fixed diagonal ridge',
               preserve_same_registrations=True,minimum_effect_pp=3,
               sources={str(f):sha(f) for f in inputs})
    model['identity_sha256']=digest(model)
    assert not PLAN.exists()
    write(PLAN,model)


def analyze(packed,indices,fit_coefficients=None):
    dataset={k:packed[k][indices] for k in ('raw','shifted','episode')}
    q,r,d=dataset['raw'][:,0],dataset['raw'][:,1],dataset['raw'][:,3]
    terms=q*(r-d)
    weights=weight_by_episode(dataset['episode'],np.ones(len(q)))
    if fit_coefficients is None:
        return score_fit(terms,weights)
    return dict(raw_cosine=terms.sum(-1),identity_alignment=terms@fit_coefficients,
                shifted_query=(dataset['shifted']*(r-d))@fit_coefficients),dataset['episode']


def stats(score,demos):
    items=['raw_cosine','identity_alignment','shifted_query']
    group=np.asarray([[np.mean(np.where(score[name][demos==d]==0,.5,score[name][demos==d]>0))
                       for name in items] for d in np.unique(demos)])
    picks=np.random.default_rng(211).integers(0,len(group),size=(10_000,len(group)))
    sample=group[picks].mean(axis=1)
    ci=lambda values:np.quantile(values,[.025,.975]).tolist()
    return dict(means=dict(zip(items,group.mean(axis=0).tolist(),strict=True)),episodes=len(group),pairs=len(demos),
                against_cosine=float((group[:,1]-group[:,0]).mean()),against_cosine_95=ci(sample[:,1]-sample[:,0]),
                against_shift=float((group[:,1]-group[:,2]).mean()),against_shift_95=ci(sample[:,1]-sample[:,2]))


def run():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    jobs=accounting_recovery.resolve(p['feature_job'])
    raw=data.checked()
    outputs={}
    ep={}
    for i,split in enumerate(('train','validation')):
        entry=jobs[i]
        directory=data.BASE/f"GPU_{entry['job']}_{split}"
        evidence=read(directory/'completed.json')
        assert evidence['job']==entry['job'] and evidence['plan']==raw['identity_sha256']
        assert evidence['rows']==digest(raw['records'][split]) and sha(evidence['data'])==evidence['sha256']
        assert evidence['original_clean_only'] and evidence['no_training_updates'] and evidence['new_rollouts']==0
        with np.load(evidence['data'],allow_pickle=False) as stored:
            pack={k:stored[k] for k in ('raw','misregistered')}
        rows=raw['records'][split]
        index=[i for i,row in enumerate(rows) if row['camera']==1 and row['other'] is not None]
        pack['shifted']=pack.pop('misregistered')
        pack['episode']=np.asarray([row['window']['episode_index'] for row in rows])
        outputs[split]=(pack,index)
        ep[split]={int(pack['episode'][i]) for i in index}
    assert not ep['train'] & ep['validation']
    weights=analyze(*outputs['train'])
    scores,demos=analyze(*outputs['validation'],fit_coefficients=weights)
    result=stats(scores,demos)
    gate=(result['against_cosine']>=p['minimum_effect_pp']/100 and result['against_cosine_95'][0]>0
          and result['against_shift_95'][0]>0)
    model=BASE/'wrist_identity_coefficients.npz'
    assert not model.exists()
    np.savez(model,coefficient=weights)
    write(BASE/'verified.json',dict(utc=now(),plan=p['identity_sha256'],original_clean_only=True,
                                independent_wrist_test=result,training= dict(pairs=len(outputs['train'][1]),episodes=len(ep['train'])),
                                coefficient_sha256=sha(model),nominate_policy_alignment=bool(gate),
                                training_updates=0,new_rollouts=0))
    print(result,gate,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
