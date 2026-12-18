"""Isolate the current wrist action memory affected by a clean-gated RGB atlas."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v259_gallery_attention import probe
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v404_dino_protected_atlas import study as original
from v406_texture_activated_wrist_atlas import development as activation


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
NATIVE=original.native
Wrist=NATIVE.temporal.INDICES['current_wrist']
MODES=('all_current_wrist','edited_background','protected_foreground')
read=original.read


def coefficients(edited, foreground):
    assert edited.shape==foreground.shape==(256,256) and not (edited&foreground).any()
    fraction=cv2.resize(edited.astype(np.float32),(14,14),interpolation=cv2.INTER_AREA).ravel().clip(0,1)
    mask=foreground[tuple((original.fit.atlas.CENTRES[:, ::-1]*256).astype(int).T)]
    # A nominal grid boundary can straddle a pixel. The protected part always wins.
    fraction[mask]=0.
    return dict(all_current_wrist=np.ones(196,dtype=np.float32),edited_background=fraction,
                protected_foreground=mask.astype(np.float32))


def memory_mix(native, proposed, weight):
    assert len(native)==len(proposed)==8 and weight.shape==(196,)
    assert np.isfinite(weight).all() and ((weight>=0)&(weight<=1)).all()
    active=weight>0
    if not active.any():
        return native
    index=torch.as_tensor(Wrist[active],device=native[0].device)
    strength=torch.as_tensor(weight[active],device=native[0].device).reshape(1,-1,1)
    mixed=[]
    for base, candidate in zip(native,proposed,strict=True):
        assert base.shape==candidate.shape==(1,784,2048) and base.dtype==candidate.dtype
        val=torch.lerp(base.index_select(1,index).float(),candidate.index_select(1,index).float(),strength)
        result=base.clone()
        result.index_copy_(1,index,val.to(base.dtype))
        mixed.append(result)
    return mixed


def fixture():
    edited=np.zeros((256,256),dtype=bool)
    foreground=edited.copy()
    edited[64:128,64:128]=True
    foreground[160:200,160:200]=True
    rows=coefficients(edited,foreground)
    assert np.count_nonzero(rows['protected_foreground']) and np.count_nonzero(rows['edited_background'])
    assert not np.any(rows['protected_foreground']*rows['edited_background'])
    fixture=torch.zeros((1,784,2048),dtype=torch.bfloat16)
    native=[fixture]*8
    new=[torch.ones_like(fixture)]*8
    for weight in rows.values():
        result=memory_mix(native,new,weight)
        nonwrist=np.setdiff1d(np.arange(784),Wrist)
        assert torch.equal(result[0][:,nonwrist],fixture[:,nonwrist])
        torch.testing.assert_close(result[0][0,Wrist,2],torch.from_numpy(weight).to(fixture.dtype),atol=0,rtol=0)
    assert memory_mix(native,new,np.zeros(196,dtype=np.float32)) is native


def freeze():
    torch.set_num_threads(1)
    fixture()
    old=original.checked()
    prev=read(activation.PLAN)
    assert prev['identity_sha256']==digest({k:v for k,v in prev.items() if k!='identity_sha256'})
    assert prev['readout']==old['readout'] and prev['checkpoint']==old['checkpoint'] and prev['policy_updates']==0
    restored=[original.BASE/f'GPU_{job}/completed.json' for job in (7243315,7243316)]
    validated=read(original.BASE/'verified.json')
    assert all(sha(p)==validated['sources'][str(p)] for p in restored)
    files=(Path(__file__),original.PLAN,activation.PLAN,original.BASE/'verified.json',
           activation.BASE/'verified.json',*restored,*sorted(BASE.glob('*.sbatch')))
    p={key:old[key] for key in ('renderer','checkpoint','readout','snapshot','pairs','parts','leads','historical_background_failed')}
    p.update(utc=now(),cutoff=prev['training_only_cutoff'],action_positions=Wrist.tolist(),previous=[str(p) for p in restored],
             sources={str(f):sha(f) for f in files},new_rollout_count=0,policy_updates=0,modes=MODES)
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print('WRIST_MEMORY_PARTITION_LOCK',p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items()) and p['action_positions']==Wrist.tolist()
    return p


def render(part,suite,temp):
    checked()
    with patch.object(original,'BASE',BASE):
        original.render(part,suite,temp)


@torch.no_grad()
def measure(part):
    from wrappers.models import CurrentObservation

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    output={}
    with TemporaryDirectory(dir='/tmp',prefix='researcher_partition_') as temp:
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-m','v407_wrist_atlas_memory_partition.study','render',str(part),suite,temp],check=True)
        upstream=NATIVE.temporal.checked()
        receipts={str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json') if f.stem in upstream['archive_render']}
        assert len(receipts)==30
        assert all(upstream['sources'][upstream['archive_render'][Path(f).stem]]==h for f,h in receipts.items())
        g=probe.checked()
        rt=NATIVE.regional.restored(out,p,g['source_checkpoint'],g)
        seal=FrozenCheckpointFingerprint()
        fingerprint=seal(rt.model)
        assert fingerprint==g['source_checkpoint']['fingerprint']
        rt.model.eval().requires_grad_(False)
        candidate=original.AtlasCorrection(p['readout'])
        _,_,starts,archive=NATIVE.replay.inputs(p['snapshot'])
        old=NATIVE.read(NATIVE.history.OLD_ACTIONS)['rows']
        old_actions=read(p['previous'][part])['rows']
        for case in p['parts'][str(part)]:
            anchor=p['pairs'][case]
            instruction=starts['cases'][case]['actual']['instruction']
            assert instruction==starts['cases'][anchor]['actual']['instruction']
            with (np.load(Path(temp)/f'{anchor}.npz',allow_pickle=False) as a,
                  np.load(Path(temp)/f'{case}.npz',allow_pickle=False) as b):
                for lead in p['leads']:
                    key=f'{case}:{lead}'
                    ref=old[key]
                    NATIVE.regional.check_pair((a,b),out,anchor,case,lead,ref,p,archive)
                    obs=CurrentObservation(*(b[f'{lead}_{k}'] for k in ('image','wrist','pose')),instruction)
                    corrected, edited, protected=candidate.apply(obs,(activation.METHOD,))[activation.METHOD]
                    count=int(edited.sum())
                    assert count==old_actions[key]['changed_pixels'][activation.METHOD]
                    seed=ref['seed']
                    native=NATIVE.regional.memory(rt,obs,seed)
                    base=NATIVE.regional.action(rt,obs,seed,native)
                    np.testing.assert_array_equal(base,ref['blocks']['ood'])
                    active=count>p['cutoff']
                    weights=coefficients(edited,protected)
                    if active:
                        corrected_memory=NATIVE.regional.memory(rt,corrected,seed)
                        full=NATIVE.regional.action(rt,corrected,seed,corrected_memory)
                        np.testing.assert_array_equal(full,old_actions[key]['actions'][activation.METHOD])
                        readings={name:NATIVE.regional.action(rt,obs,seed,memory_mix(native,corrected_memory,w))
                                  for name,w in weights.items()}
                    else:
                        full=base
                        readings={name:base for name in MODES}
                    output[key]=dict(case=case,task=ref['task'],lead=lead,seed=seed,physics=ref['exact_physics'],
                                     active=active,modified_pixels=count,active_slots={k:int((w>0).sum()) for k,w in weights.items()},
                                     actions={name:value.tolist() for name,value in dict(base=base,full=full,**readings).items()})
            if len(output)%10==0:
                print('WRIST_MEMORY_PARTITION',part,len(output),flush=True)
    assert len(output)==40 and seal(rt.model)==fingerprint
    write(out/'completed.json',dict(plan=p['identity_sha256'],part=part,rows=output,receipts=receipts,
                                     policy_updates=0,new_rollouts=0))


def audit(jobs):
    p=checked()
    old=NATIVE.read(NATIVE.history.OLD_ACTIONS)['rows']
    result=[]
    sources={}
    for part,j in enumerate(jobs):
        slurm_done(j)
        path=BASE/f'GPU_{j}/completed.json'
        raw=read(path)
        assert raw['plan']==p['identity_sha256'] and raw['part']==part and raw['policy_updates']==raw['new_rollouts']==0
        assert len(raw['receipts'])==30 and all(sha(f)==h for f,h in raw['receipts'].items())
        assert set(raw['rows'])=={f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        previous=read(p['previous'][part])['rows']
        for key,row in raw['rows'].items():
            ref=old[key]
            assert row['actions']['base']==ref['blocks']['ood'] and row['seed']==ref['seed'] and row['physics']==ref['exact_physics']
            assert row['active']==(row['modified_pixels']>p['cutoff'])
            if row['active']:
                assert row['actions']['full']==previous[key]['actions'][activation.METHOD]
            else:
                assert all(a==row['actions']['base'] for a in row['actions'].values())
            xyz=np.asarray(ref['blocks']['clean'])[:4,:3]
            errors={k:float(np.sqrt(np.mean((np.array(v)[:4,:3]-xyz)**2))) for k,v in row['actions'].items()}
            result.append(dict(row,errors=errors))
        sources[str(path)]=sha(path)
    for row in result:
        del row['actions']
    summary={}
    for lead in p['leads']:
        rows=[r for r in result if r['lead']==lead]
        summary[str(lead)]={m:NATIVE.regional.paired(rows,m,'base') for m in ('base','full',*MODES)}
    write(BASE/'verified.json',dict(utc=now(),plan=p['identity_sha256'],pairs=len(result),
                  active=sum(r['active'] for r in result),summary=summary,rows=result,sources=sources,policy_updates=0,new_rollouts=0))
    print('WRIST_MEMORY_PARTITION_VERIFIED',summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    stages.add_parser('measure').add_argument('part',type=int,choices=(0,1))
    stages.add_parser('audit').add_argument('jobs',nargs=2)
    sub=stages.add_parser('render')
    sub.add_argument('part',type=int,choices=(0,1))
    sub.add_argument('suite',choices=('clean','plus'))
    sub.add_argument('temp')
    args=vars(cli.parse_args())
    {'freeze':freeze,'measure':measure,'audit':audit,'render':render}[args.pop('stage')](**args)
