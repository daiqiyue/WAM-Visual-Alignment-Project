"""Verify each actual full 5k run and its three lossless FP32 states on CPU."""
import argparse
import gzip
import json
import os
from pathlib import Path
import torch
from .common import BASE,ARMS,checked as qualification_plan,read,write,sha,done
from .segments import checked


def main():
    cli=argparse.ArgumentParser();cli.add_argument('arm',choices=ARMS);arm=cli.parse_args().arm
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/f'{arm}_training_verified.json').exists()
    p=checked(arm);pointer=read(BASE/f'{arm}_training_gpu_completed.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];r=read(pointer['path'])
    assert r['plan']==p['identity_sha256'] and r['arm']==arm and r['step']==15000
    assert r['newly_retained_updates_including_qualification']==5000
    assert r['fixed_reference_fingerprint']==p['initialization']['fingerprint']
    assert r['cold_boundary_next_update_exact'] and r['full_optimizer_rng_parameter_restore'] and r['physical_action_restore_exact']
    q=read(BASE/'qualification_verified.json')['results'][arm]
    assert sha(q['updates_path'])==q['updates_sha256'] and sha(r['updates_path'])==r['updates_sha256']
    rows=[json.loads(line) for file in (q['updates_path'],r['updates_path']) for line in Path(file).read_text().splitlines()]
    assert len(rows)==5000
    for row,spec in zip(rows,p['schedule'],strict=True):
        assert row['step']==spec['index']+1 and row['key']==spec['reference']['key']
        assert row['reference_weight']==1. and row['weight']==p['alignment_weight']
        assert (row['auxiliary'] is None)==(arm=='reference_control')
    checkpoints=[(q['checkpoint'],qualification_plan(arm))]
    for seg in r['segments']:
        assert sha(seg['path'])==seg['sha256'];s=read(seg['path'])
        assert s['plan']==p['identity_sha256'] and s['job']==r['job']
        checkpoints.append((s['checkpoint'],p))
    for receipt,plan in checkpoints:
        path=Path(receipt['path'])
        assert path.stat().st_size==receipt['bytes']<=100_000_000 and sha(path)==receipt['sha256']
        with gzip.open(path,'rb') as stream:x=torch.load(stream,map_location='cpu',weights_only=False)
        assert x['plan_sha256']==plan['identity_sha256'] and x['sources']==plan['sources']
        assert x['exact_training_resume_available'] and len(x['parameters'])==336
        assert sum(v.numel() for v in x['parameters'].values())==8160256
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x['parameters'].values())
        assert len(x['optimizer']['state'])==336
        assert all(v[k].dtype==torch.float32 and torch.isfinite(v[k]).all()
                   for v in x['optimizer']['state'].values() for k in ('exp_avg','exp_avg_sq'))
        del x
    assert r['coverage']['unique_episodes']==308 and r['coverage']['unique_windows']==4880
    write(BASE/f'{arm}_training_verified.json',dict(audit_job=os.environ['SLURM_JOB_ID'],completed=True,
        plan=p['identity_sha256'],result=r,full5000_schedule_exact=True,three_complete_FP32_states_verified=True,
        new_rollouts=0,source=str(Path(__file__)),source_sha256=sha(__file__)))
    print('PAIRED_FIXED5000_FULL_CPU_AUDIT_PASSED',arm,flush=True)


if __name__=='__main__':main()
