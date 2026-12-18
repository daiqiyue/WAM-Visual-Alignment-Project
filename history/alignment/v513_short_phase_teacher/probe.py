"""Measure causal V-JEPA2 signal over 16 recorded clean demonstration frames."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v66_arps.temporal import TargetTimeline
from v67_arps.common import ASSETS


HERE = Path(__file__).resolve().parent
PLAN = HERE/'plan.json'
PHASE = HERE.parent/'v463_clean_grasp_target_prior/verified.json'
PREVIOUS = HERE.parent/'v509_joint_target_specificity/plan_string_keys.json'
TEACHER_RECEIPT = HERE.parent/'v67_arps/teacher_assets_completed.json'
ARCHIVE = HERE.parent/'v103_action_key_relation/completed.json'
JITTER = (-11,-7,-3,0)


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    phase,previous = read(PHASE),read(PREVIOUS)
    assert phase['optimizer_updates']==phase['plus_inputs']==0 and len(phase['rows'])==71
    phase_plan = PHASE.with_name('plan.json')
    assert phase['plan']==read(phase_plan)['identity']
    assert all(sha(path)==h for path,h in previous['sources'].items())
    events = {r['episode']:r for r in phase['rows']}
    parents = {r['episode']:r for r in read(phase_plan)['roster'] if r['split']=='validation'}
    samples = []
    for early,late in previous['pairs']['within_episode']:
        window = previous['windows'][str(early)]
        episode = window['episode']
        event,parent = events[episode],parents[episode]
        assert episode==previous['windows'][str(late)]['episode']
        assert event['task']==window['task']==parent['task']
        close = event['close_step']
        assert 0<=close<parent['length'] and sha(parent['parquet'])==parent['sha256']
        endpoints = [close-32,close-16] if close>=44 else None
        samples.append(dict(episode=episode,task=event['task'],close=close,endpoints=endpoints,
                            parquet=parent['parquet'],parquet_sha256=parent['sha256'],old_reference=early,
                            old_frame=window['frame']))
    assert len(samples)==10 and any(row['endpoints'] for row in samples)
    files = (Path(__file__),HERE/'GPU.sbatch',HERE/'AUDIT.sbatch',PREVIOUS,PHASE,phase_plan,TEACHER_RECEIPT,
             ARCHIVE,ROOT/'dataset_split_v3.json',ASSETS/'teacher_stats.json',HERE.parent/'v67_arps/teacher.py',
             HERE.parent/'v506_paired_visual_readout/objective.py')
    p = dict(samples=samples,cadence=TargetTimeline().history,alternative=JITTER,
             metric='Per camera, RMS separation between the two endpoints versus the largest RMS from changing only the preceding sample times at either endpoint.',
             no_early_padding=True,plus_inputs=0,optimizer_updates=0,new_rollouts=0,
             sources={str(path):sha(path) for path in files})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('SHORT_PHASE_TEACHER_LOCKED',p['identity_sha256'],len(samples),sum(s['endpoints'] is not None for s in samples),flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher
    from v97_temporal_correspondence.objective import centered_unit
    from v506_paired_visual_readout.objective import readout_relation

    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    alloc = dict(field.split('=',1) for field in raw.split() if '=' in field)
    assert (alloc['JobState'],alloc['Account'],alloc['Partition'],alloc['QOS'])==('RUNNING','ece','ice-gpu','coc-ice')
    assert 'gres/gpu:v100=1' in alloc['AllocTRES'] and torch.cuda.get_device_capability()==(7,0)
    assert float(torch.ones(16,device='cuda').sum())==16
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p = checked()
    for f in read(TEACHER_RECEIPT)['files']:
        assert sha(ASSETS/'teacher'/f['name'])==f['sha256']
    model = Teacher()
    dataset = Windows('validation')
    archive = read(ARCHIVE)
    src = Path(archive['GPU_result'])
    assert sha(src)==archive['GPU_result_sha256']
    refs = {row['index']:row for row in read(src)['samples'] if row['split']=='validation'}
    out = HERE/f'GPU_{job}'
    out.mkdir()

    @torch.no_grad()
    def feature(images,indices):
        assert len(indices)==4 and list(indices)==sorted(indices)
        clips = [images[cam][list(indices)] for cam in ('image','wrist_image')]
        x = model.processor(videos=clips,return_tensors='pt')['pixel_values_videos'].float().cuda()
        assert x.shape==(2,4,3,256,256)
        f = pool_video_tokens(model.encode(x),4,16,8).reshape(1,2,64,1024)
        return (f-model.mean.cuda())/model.std.cuda()

    rows = []
    for sample in p['samples']:
        episode,reference_frame = sample['episode'],sample['old_frame']
        table,images = dataset.episode(episode)
        assert dataset.spec(sample['old_reference'])['episode_index']==episode
        assert sha(sample['parquet'])==sample['parquet_sha256']
        ref = refs[sample['old_reference']]
        assert ref['episode_index']==episode and sha(ref['relation_file'])==ref['relation_sha256']
        with np.load(ref['relation_file'],allow_pickle=False) as packet:
            known = packet['teacher_repeat']
        unit = centered_unit(feature(images,model.timeline.causal_clip(reference_frame,len(table))))
        error = float(np.max(np.abs((unit @ unit.mT).cpu().numpy()-known)))
        assert np.isfinite(error) and error<=5e-4, error
        endpoints = sample['endpoints']
        result = dict(episode=episode,task=sample['task'],close=sample['close'],endpoints=endpoints,
                      long_reference_gram_max_error=error,views=None)
        if endpoints is not None:
            fields = []
            for cadence in (p['cadence'],p['alternative']):
                pair = []
                for e in endpoints:
                    t = tuple(e+offset for offset in cadence)
                    assert min(t)>=0 and max(t)==e<sample['close']
                    f = feature(images,t)
                    pair.append(readout_relation(f,f)[0].cpu().numpy().astype('float64'))
                fields.append(np.stack(pair))
            main,other = fields
            between = np.sqrt(np.square(main[1]-main[0]).mean(axis=(1,2)))
            same = np.sqrt(np.square(main-other).mean(axis=(2,3))).max(axis=0)
            assert np.isfinite(between).all() and np.isfinite(same).all()
            result['views'] = [dict(between=float(a),same_current_cadence_change=float(b),
                                    gap=float(a-b),ratio=float(a/b) if b>1e-10 else None)
                               for a,b in zip(between,same,strict=True)]
        rows.append(result)
        print('SHORT_PHASE_TEACHER_EPISODE',episode,result['views'],flush=True)
    assert all(not q.requires_grad for q in model.model.parameters())
    write(out/'completed.json',dict(plan=p['identity_sha256'],job=job,rows=rows,device=torch.cuda.get_device_name(),
                                   optimizer_updates=0,new_rollouts=0,plus_inputs=0))


def audit(job):
    p = checked()
    s = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
    assert f'{job}|COMPLETED|0:0' in s.splitlines()
    measurement = HERE/f'GPU_{job}/completed.json'
    r = read(measurement)
    assert r['plan']==p['identity_sha256'] and r['job']==job and 'V100' in r['device'].upper()
    assert r['optimizer_updates']==r['new_rollouts']==r['plus_inputs']==0
    for observed,source in zip(r['rows'],p['samples'],strict=True):
        assert all(observed[k]==source[k] for k in ('episode','close','task','endpoints'))
        assert observed['long_reference_gram_max_error']<=5e-4
        assert (observed['views'] is None)==(observed['endpoints'] is None)
    measured = [row for row in r['rows'] if row['views'] is not None]
    counts = {}
    for i,view in enumerate(('external','wrist')):
        scores = [row['views'][i] for row in measured]
        counts[view] = dict(separated=sum(s['gap']>0 for s in scores),median_gap=median(s['gap'] for s in scores),
                            median_ratio=median(s['ratio'] for s in scores if s['ratio'] is not None))
    out = HERE/'verified.json'
    assert not out.exists()
    write(out,dict(utc=now(),plan=p['identity_sha256'],source=str(measurement),source_sha256=sha(measurement),
                   measured=len(measured),unavailable=len(r['rows'])-len(measured),summary=counts,optimizer_updates=0,new_rollouts=0))
    print('SHORT_PHASE_TEACHER_VERIFIED',counts,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode',required=True)
    sub.add_parser('freeze'); sub.add_parser('run'); sub.add_parser('audit').add_argument('job')
    args = vars(cli.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('mode')](**args)
