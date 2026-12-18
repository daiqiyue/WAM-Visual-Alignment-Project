"""Compare task-geometric attention and its shift control through real frozen actions."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v432_causal_motion_attention import reader
from v440_clean_patch_memory_retrieval import probe as replay
from v463_clean_grasp_target_prior import cue


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
ARMS = ('native','task_region','shifted_region')
IDENTITY = ROOT.parent/'v454_task_identity_audit/task_identity.json'
REPLAY_AUDIT = ROOT.parent/'v452_envelope_ood_transfer/verified.json'
HELD_AUDIT = ROOT.parent/'v459_instruction_matched_patch_retrieval/verified.json'
CUE_AUDIT = cue.ROOT/'clean_camera_cue_verified.json'
read = replay.read


def freeze():
    assert not PLAN.exists()
    reader.fixture()
    spatial, audited = read(CUE_AUDIT), read(REPLAY_AUDIT)
    assert not spatial['hard_mask'] and spatial['optimizer_updates']==spatial['plus_fit_inputs']==0
    assert all(sha(f)==h for f,h in spatial['sources'].items())
    fixture=ROOT/'action_cpu_check.json'
    assert read(fixture)['sources'][str(Path(__file__))]==sha(Path(__file__))
    contract, historical = replay.slots.checked(), replay.checked()
    assert historical['checkpoint']==contract['checkpoint']
    coverage = {f'{case}:{t}' for cohort in contract['parts'].values() for case in cohort for t in contract['leads']}
    assert len(coverage)==80 and set(audited['rows'])==coverage
    assert read(HELD_AUDIT)['held_clean_rows_exact']==20
    sources = (Path(__file__),Path(cue.__file__),Path(reader.__file__),cue.CAMERA,cue.SUPPORT,cue.SPLIT,CUE_AUDIT,
               replay.PLAN,replay.ROOT/'verified.json',replay.slots.PLAN,replay.slots.parent.OLD_ACTIONS,REPLAY_AUDIT,HELD_AUDIT,IDENTITY,
               ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',fixture,cue.ROOT/'reader_cpu_check.json')
    p = dict(sources={str(f):sha(f) for f in sources},checkpoint=contract['checkpoint'],
             archive=contract['identity_sha256'],original_retrieval=historical['identity_sha256'],
             parts=contract['parts'],pairs=contract['pairs'],leads=contract['leads'],held=historical['roster']['validation'],
             arms=ARMS,log_odds=spatial['log_odds'],
             primary='Same-state first-four physical XYZ RMS and full-eight gripper disagreement relative to the archived clean policy block. Held demonstrations have the original demonstrated target.',
             control='Identical positive log-odds values rolled by seven rows and columns. Total exterior-current attention mass and other camera/time slots are preserved.',
             no_image_preprocessing=True,plus_fit_inputs=0,optimizer_updates=0,new_rollouts=0,formal_holdout_accessed=False)
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('PROJECTED_GRASP_ACTION_LOCKED',p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def actions(runtime,obs,seed,field):
    import torch

    regional = replay.slots.regional
    memory = regional.memory(runtime,obs,seed)
    observed = {'native':regional.action(runtime,obs,seed,memory).tolist()}
    for shifted, arm in enumerate(ARMS[1:]):
        weights = field.weights(obs.instruction,bool(shifted))
        offsets = torch.from_numpy(weights.flatten()).to(device=memory[0].device)
        with reader.applied(runtime,offsets) as used:
            observed[arm] = regional.action(runtime,obs,seed,memory).tolist()
        assert len(used)==(32 if weights.any() else 0)
    return observed, dict(task=field.priors[obs.instruction][0],area=int(np.count_nonzero(weights)))


def render(part,suite,path):
    with patch.object(replay,'ROOT',ROOT):
        replay.render(part,suite,path)


def score(part,folder,dest,plan,source,starts,archive,runtime,field):
    from wrappers.models import CurrentObservation

    original=read(replay.slots.parent.OLD_ACTIONS)['rows']
    rows={}
    for case in plan['parts'][part]:
        partner=plan['pairs'][case]
        instruction=starts['cases'][case]['actual']['instruction']
        assert instruction==starts['cases'][partner]['actual']['instruction']
        with (np.load(folder/f'{partner}.npz',allow_pickle=False) as clean,
              np.load(folder/f'{case}.npz',allow_pickle=False) as plus):
            for lead in plan['leads']:
                key=f'{case}:{lead}'; old=original[key]
                replay.slots.regional.check_pair((clean,plus),dest,partner,case,lead,old,source,archive)
                obs=CurrentObservation(*(plus[f'{lead}_{name}'] for name in ('image','wrist','pose')),instruction)
                blocks,details=actions(runtime,obs,old['seed'],field)
                assert blocks['native']==old['blocks']['ood']
                rows[key]=dict(task=old['task'],instruction=instruction,seed=old['seed'],lead=lead,
                               physics=old['exact_physics'],blocks=blocks,geometry=details)
        if len(rows)%10==0:
            print('PROJECTED_GRASP_ACTION_BLOCKS',part,len(rows),flush=True)
    return rows


def score_held(part,p,runtime,field,seed):
    from v6.data import Windows

    history={r['episode']:r for r in read(replay.ROOT/'verified.json')['clean']}
    data=Windows('validation')
    rows=[]
    for spec in p['held']:
        if spec['task']%2!=int(part):
            continue
        obs,truth=replay.observation(data,spec)
        blocks,details=actions(runtime,obs,seed,field)
        old=history[spec['episode']]
        assert details['task']==spec['task'] and old['frame']==spec['frame']
        assert blocks['native']==old['blocks']['native'] and truth.tolist()==old['demonstrated']
        rows.append(dict(**spec,blocks=blocks,geometry=details,demonstrated=truth.tolist(),seed=seed))
    return rows


def run(part):
    import torch
    from v259_gallery_attention import probe as gallery
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert 'H100' in torch.cuda.get_device_name().upper()
    p,source=checked(),replay.slots.checked()
    assert p['archive']==source['identity_sha256']
    _,_,starts,archive=replay.slots.replay.inputs(source['snapshot'])
    out=ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp',prefix='projected_grasp_') as work:
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-u','-m',__spec__.name,'render',part,suite,work],check=True)
        receipts={str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json')
                  if f.stem in source['archive_render']}
        assert len(receipts)==30 and all(source['sources'][source['archive_render'][Path(f).stem]]==h for f,h in receipts.items())
        cfg=gallery.checked()
        point=cfg['source_checkpoint']
        assert point['receipt']['sha256']==p['checkpoint']
        runtime=replay.slots.regional.restored(out,source,point,cfg)
        fingerprint=FrozenCheckpointFingerprint()
        assert fingerprint(runtime.model)==point['fingerprint']
        runtime.model.requires_grad_(False)
        field=cue.CleanExternalCue()
        with torch.no_grad():
            rows=score(part,Path(work),out,p,source,starts,archive,runtime,field)
            held=score_held(part,p,runtime,field,read(replay.PLAN)['bank_diffusion_seed'])
        assert len(rows)==40 and len(held)==10 and fingerprint(runtime.model)==point['fingerprint']
    write(out/'completed.json',dict(part=part,plan=p['identity_sha256'],rows=rows,held=held,render_receipts=receipts,
          optimizer_updates=0,plus_fit_inputs=0,new_rollouts=0,temporary_images_removed=not Path(work).exists()))


def audit(job0,job1):
    p,source=checked(),replay.slots.checked()
    old=read(replay.slots.parent.OLD_ACTIONS)['rows']
    identity=read(IDENTITY)
    rows,held,files={},[],{}
    for part,job in enumerate((job0,job1)):
        slurm_done(job)
        path=ROOT/f'GPU_{job}/completed.json'
        r=read(path)
        assert r['plan']==p['identity_sha256'] and r['part']==str(part)
        assert r['optimizer_updates']==r['new_rollouts']==r['plus_fit_inputs']==0 and r['temporary_images_removed']
        assert len(r['render_receipts'])==30
        assert all(sha(f)==h==source['sources'][source['archive_render'][Path(f).stem]] for f,h in r['render_receipts'].items())
        assert set(r['rows'])=={f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        assert not (r['rows'].keys() & rows.keys())
        rows.update(r['rows']); held.extend(r['held']); files[str(path)]=sha(path)
    assert set(rows)==set(old) and len(rows)==80 and len(held)==20
    assert sorted(r['episode'] for r in held)==sorted(r['episode'] for r in p['held'])
    field=cue.CleanExternalCue()
    with patch.object(replay,'ARMS',ARMS):
        for key,r in rows.items():
            case=key.rsplit(':',1)[0]
            mapping=identity['benchmark_to_training'][str(r['task'])]
            d=identity['cases'][case]
            assert r['instruction']==mapping['instruction'] and r['task']==d['benchmark_task']
            assert r['geometry']==dict(task=d['reference_task'],area=int(np.count_nonzero(field.weights(r['instruction']))))
            assert r['blocks']['native']==old[key]['blocks']['ood'] and r['physics']==old[key]['exact_physics'] and r['seed']==old[key]['seed']
            r['metrics']=replay.metrics(r['blocks'],old[key]['blocks']['clean'])
        for r in held:
            r['metrics']=replay.metrics(r['blocks'],r['demonstrated'])
        summary={str(lead):replay.summarize([r['metrics'] for r in rows.values() if r['lead']==lead]) for lead in p['leads']}
        summary['clean_held']=replay.summarize([r['metrics'] for r in held])
    target=ROOT/'verified.json'
    assert not target.exists()
    write(target,dict(plan=p['identity_sha256'],sources=files,rows=rows,held=held,summary=summary,
                      optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0))
    print('PROJECTED_GRASP_ACTION_VERIFIED',summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part',choices=('0','1'))
    renderer=sub.add_parser('render')
    renderer.add_argument('part',choices=('0','1')); renderer.add_argument('suite',choices=('clean','plus')); renderer.add_argument('path')
    reviewer=sub.add_parser('audit')
    reviewer.add_argument('job0'); reviewer.add_argument('job1')
    a=vars(cli.parse_args())
    {'freeze':freeze,'render':render,'run':run,'audit':audit}[a.pop('stage')](**a)
