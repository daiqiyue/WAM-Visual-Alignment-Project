"""Reproduce frozen pregrasp actions with a blind protected wrist atlas."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v397_target_context_rgb import study as native
from v403_wrist_foreground_protection import fit

from .core import ALPHA, ARMS, BASE, RGB_THRESHOLD, AtlasCorrection, fixture


PLAN=BASE/'plan.json'
MODES=('original_background','matched_clean',*ARMS)
read=native.read


def freeze(job):
    slurm_done(job)
    fixture()
    source=fit.BASE/f'GPU_{job}'
    results, training = [read(source/f) for f in ('completed.json','plan.json')]
    assert results['plan']==training['identity_sha256']
    assert results['plus_cases']==results['policy_updates']==0 and len(results['rows'])==810
    assert training['plus_input_count']==0 and training['deployment_validation_selection'] is False
    assert training['identity_sha256']==digest({k:v for k,v in training.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in training['full_source_hash'].items())
    point=source/'readout.npz'
    assert sha(point)==results['model_receipt_sha256']
    p=native.checked()
    p.update(utc=now(),alpha=ALPHA,rgb_threshold=RGB_THRESHOLD,readout=str(point),
             reference_plan=p['identity_sha256'],modes=MODES,new_training_updates=0,new_scores=0)
    paths=(Path(__file__),BASE/'core.py',native.PLAN,source/'plan.json',source/'completed.json',point,
           fit.ATLAS,fit.ENCODER/'model.safetensors',*sorted(BASE.glob('*.sbatch')))
    p['sources'].update({str(f):sha(f) for f in paths})
    del p['identity_sha256']
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print('DINO_ATLAS_ACTION_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def render(part,suite,temp):
    checked()
    with patch.object(native,'BASE',BASE):
        native.render(part,suite,temp)


def measure(part):
    import torch
    from v259_gallery_attention import probe
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    fixture()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp',prefix='researcher_dino_atlas_') as temp:
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-m','v404_dino_protected_atlas.study','render',str(part),suite,temp],check=True)
        upstream=native.temporal.checked()
        receipts={str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json') if f.stem in upstream['archive_render']}
        assert len(receipts)==30
        assert all(upstream['sources'][upstream['archive_render'][Path(f).stem]]==h for f,h in receipts.items())
        gallery=probe.checked()
        runtime=native.regional.restored(out,p,gallery['source_checkpoint'],gallery)
        seal=FrozenCheckpointFingerprint()
        fingerprint=seal(runtime.model)
        assert fingerprint==gallery['source_checkpoint']['fingerprint']
        runtime.model.eval().requires_grad_(False)
        correction=AtlasCorrection(p['readout'])
        measured=[]

        def inputs(clean, plus, target, _):
            outputs=correction.apply(plus)
            measured.append({name:dict(target_pixels=int(target.sum()),
                                    target_protected=int((mask&target).sum()),
                                    target_changed=int((edits&target).sum()),
                                    changed_total=int(edits.sum()))
                             for name,(_,edits,mask) in outputs.items()})
            return dict(original_background=plus,matched_clean=clean,**{name:row[0] for name,row in outputs.items()})

        with torch.no_grad(), patch.multiple(native,MODES=MODES,inputs=inputs):
            rows=native.measure(runtime,p,part,Path(temp),out)
        assert len(rows)==len(measured)==40 and seal(runtime.model)==fingerprint
        for row, coverage in zip(rows.values(),measured,strict=True):
            assert all(row['changed_pixels'][name]==coverage[name]['changed_total'] for name in ARMS)
            row['mask_audit']=coverage
    write(out/'completed.json',dict(plan=p['identity_sha256'],part=part,rows=rows,receipts=receipts,
                                     candidate_uses_current_only=True,optimizer_updates=0,new_rollouts=0))


def audit(jobs):
    p=checked()
    old=read(native.history.OLD_ACTIONS)['rows']
    results=[]
    sources={}
    for part,job in enumerate(jobs):
        slurm_done(job)
        path=BASE/f'GPU_{job}/completed.json'
        proof=read(path)
        assert proof['plan']==p['identity_sha256'] and proof['part']==part and proof['candidate_uses_current_only']
        assert proof['optimizer_updates']==proof['new_rollouts']==0
        assert all(sha(f)==h for f,h in proof['receipts'].items()) and len(proof['receipts'])==30
        assert set(proof['rows'])=={f'{case}:{lead}' for lead in p['leads'] for case in p['parts'][str(part)]}
        for key,row in proof['rows'].items():
            ref=old[key]
            assert row['actions']['matched_clean']==ref['blocks']['clean'] and row['actions']['original_background']==ref['blocks']['ood']
            assert row['physics']==ref['exact_physics'] and row['seed']==ref['seed']
            xyz=lambda action:np.asarray(action)[:4,:3]
            actual={key:float(np.sqrt(np.mean((xyz(block)-xyz(ref['blocks']['clean']))**2))) for key,block in row['actions'].items()}
            results.append(dict(case=row['case'],task=row['task'],lead=row['lead'],errors=actual,coverage=row['mask_audit'],
                                known_hard=row['case'] in p['historical_background_failed']))
        sources[str(path)]=sha(path)
    assert len(results)==80
    summary={}
    for lead in p['leads']:
        for key in ('all','known_hard'):
            rows=[r for r in results if r['lead']==lead and (key=='all' or r['known_hard'])]
            summary[f'{lead}/{key}']={name:dict(action=native.regional.paired(rows,name,'original_background'),
                changed_window=sum(r['coverage'][name]['changed_total']>0 for r in rows),
                changed_target_windows=sum(r['coverage'][name]['target_changed']>0 for r in rows),
                target_changed=sum(r['coverage'][name]['target_changed'] for r in rows),
                all_target_pixels=sum(r['coverage'][name]['target_pixels'] for r in rows)) for name in ARMS}
    write(BASE/'verified.json',dict(utc=now(),plan=p['identity_sha256'],samples=80,summary=summary,rows=results,
                                   sources=sources,policy_updates=0,new_scored_rollouts=0))
    print('DINO_PROTECTED_ASSAY_VERIFIED',summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze').add_argument('job')
    stages.add_parser('measure').add_argument('part',type=int,choices=(0,1))
    stages.add_parser('audit').add_argument('jobs',nargs=2)
    sub=stages.add_parser('render')
    sub.add_argument('part',type=int,choices=(0,1))
    sub.add_argument('suite',choices=('clean','plus'))
    sub.add_argument('temp')
    args=vars(cli.parse_args())
    {'freeze':freeze,'measure':measure,'audit':audit,'render':render}[args.pop('stage')](**args)
