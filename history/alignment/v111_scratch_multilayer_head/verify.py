"""Actual finished new-head state only; resource yield is never completion."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import torch
from v33.common import sha,write,now
from v92_checkpoint_io.checkpoint import decompress,stream_sha
from .common import BASE,plan


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=plan();pointer=json.loads((BASE/'GPU_completed.json').read_text())
    assert sha(pointer['result'])==pointer['sha256']
    r=json.loads(Path(pointer['result']).read_text())
    assert r['status']=='completed_fresh_head20000_GPU_pending_CPU'
    assert r['updates']==20000 and r['plan_sha256']==p['identity_sha256'] and r['head_contract']==p['head_contract']
    assert r['qualification16']['FP32_parameters_optimizer_RNG_nextupdate_exact']
    assert r['qualification16']['actual8readers_memory_tokens']==2352
    assert r['qualification16']['frozen_C0_gradients_absent']
    assert r['frozen_C0_encoder'] and not r['online_teacher'] and r['new_rollouts']==0
    rows=[]
    for source in r['source_run_directories']:
        rows.extend(json.loads(line) for line in (Path(source)/'updates.jsonl').read_text().splitlines())
    assert [q['step'] for q in rows]==list(range(1,20001))
    assert all(q['batch_windows']==32 and q['noise_repeats']==4 and not q['encoder_updated'] for q in rows)
    assert all(q['real_future_images_in_policy_input'] is False and q['visual_alignment_loss'] is None for q in rows)
    used={i for q in rows for i in q['batch_cache_indices']}
    assert used==set(range(r['cache']['windows']))==set(r['coverage']['used_cache_indices'])
    assert r['coverage']['unique_episodes']==308 and r['coverage']['training_window_exposures']==640000
    assert r['coverage']['action_noise_evaluations']==2560000
    for point in r['validation_points']:
        assert sha(point['path'])==point['sha256'] and point['windows']==142 and point['episodes']==71
    record=r['checkpoint'];cp=record['receipt'];path=Path(cp['path'])
    assert sha(path)==cp['sha256'] and path.stat().st_size==cp['bytes']
    with path.open('rb') as source:raw=decompress(source)
    assert raw.getbuffer().nbytes==cp['uncompressed_bytes'] and stream_sha(raw)==cp['uncompressed_sha256']
    saved=torch.load(raw,map_location='cpu',weights_only=False)
    assert saved['step']==20000 and saved['plan_sha256']==p['identity_sha256'] and saved['sources']==p['sources']
    assert all(value.dtype==torch.float32 and bool(torch.isfinite(value).all()) for value in saved['parameters'].values())
    assert sum(value.numel() for value in saved['parameters'].values())==p['head_contract']['all_parameters']
    assert record['restore']['parameters_exact'] and record['restore']['physical_actions_exact']
    assert saved['exact_training_resume_available']==record['optimizer_exact_resume_available']
    write(BASE/'completed.json',dict(status='completed_fresh_full_multilayer_head20000_GPU_CPU_verified',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],GPU_result=pointer['result'],GPU_result_sha256=pointer['sha256'],result=r,
        actual_new_head_parameters=p['head_contract']['all_parameters'],new_rollouts=0,
        AGRA_SVAM_integration='not run; architecture accepted upstream shape only',
        clean_and_OOD_success='unmeasured',next='Fresh capacity + actual deployment and independent clean cases before any OOD evaluation'))


if __name__=='__main__':main()
