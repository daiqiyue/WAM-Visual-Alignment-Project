"""Admission and independent audit for exact segmented continuation."""

from argparse import ArgumentParser
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from v34.verify_training import same_values
from v92_checkpoint_io.checkpoint import load,save

from .common import BASE,ROOT,ARMS,checked as old_plan,digest,done,read,sha,storage_room,write
from .state_digest import digest_state
from . import update as implementation


def fixture():
    from .test_cpu import Tiny,Data,Target,optimize,record
    torch.set_num_threads(2)
    torch.manual_seed(517)
    rt = Tiny()
    opt = optimize(rt)
    def forward(r,mem,item,target):
        return r.action_loss(mem,item),(mem[-1]-target).square().mean()
    rows = [dict(index=10000+i,window={},reference=dict(key='fixture')) for i in range(9)]
    with patch.object(implementation,'action_and_alignment',forward):
        for row in rows[:4]:
            implementation.update(rt,opt,Data(),row,.001,Target())
        with TemporaryDirectory(prefix='native-kv-split-cpu-') as temp:
            p = dict(identity_sha256='cpu_fixture_not_cosmos',sources={})
            receipt = save(Path(temp)/'state.pt.gz',rt,opt,10004,{},p)
            boundary = digest_state(record(rt,opt))
            expected_records = [implementation.update(rt,opt,Data(),row,.001,Target()) for row in rows[4:]]
            expected = record(rt,opt)
            cold = Tiny()
            cold_opt = optimize(cold)
            load(receipt,cold,p,cold_opt)
            assert digest_state(record(cold,cold_opt)) == boundary
            actual_records = [implementation.update(cold,cold_opt,Data(),row,.001,Target()) for row in rows[4:]]
            assert expected_records == actual_records and same_values(expected,record(cold,cold_opt))
            assert digest_state(expected) == digest_state(record(cold,cold_opt))
    return dict(uninterrupted9_equal_to4_checkpoint_cold5=True,all_loss_records_exact=True,
                complete_parameters_optimizer_rng_digest_exact=True,
                checkpoint_fp32_lossless=True,actual_cosmos_updates=0)


def admit():
    from .segments import PLAN,SEG
    assert not PLAN.exists()
    p0 = old_plan()
    lifecycle = read(SEG/'requeue_lifecycle_verified.json')
    done(lifecycle['audit_job'])
    assert lifecycle['actual_afterok_after_second_allocation']
    held = subprocess.check_output(['scontrol','show','job','7260526','-o'],text=True)
    assert 'JobState=PENDING' in held and 'Reason=JobHeldUser' in held and 'RunTime=00:00:00' in held
    assert not (BASE/'training_gpu_completed.json').exists()
    proof = fixture()
    write(SEG/'cpu_exact_resume_verified.json',dict(proof,cpu_job=os.environ['SLURM_JOB_ID']))
    paths = [BASE/name for name in ('segments.py','segment_cpu.py','state_digest.py','SEGMENT_CPU.sbatch',
             'SEGMENT_GPU.sbatch','development.py','execution_plan.json',
             'REQUEUE_FIXTURE_CPU.sbatch','REQUEUE_DEPENDENCY_CPU.sbatch',
             'segmentation/requeue_lifecycle_verified.json','segmentation/cpu_exact_resume_verified.json')]
    p = copy.deepcopy(p0)
    p.pop('identity_sha256')
    p['sources'].update({str(x.relative_to(ROOT)):sha(x) for x in paths})
    p['segmentation'] = dict(original_plan=p0['identity_sha256'],
          original_execution_sha256=sha(BASE/'execution_plan.json'),
          boundary_offset=2500,total_new_updates=5000,qualification_prefix_updates=16,
          additional_boundary_probe_updates_discarded=1,per_allocation_minutes=90,
          automatic_self_requeue_after_durable_boundary=True,science_fields_unchanged=True,
          actual_gpu_cold_next_update_verification_required=True,
          created_utc=datetime.now(timezone.utc).isoformat())
    p['identity_sha256'] = digest(p)
    write(PLAN,p)
    with storage_room() as capacity:
        write(SEG/'admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],status='completed',
              plan=p['identity_sha256'],previous_plan=p0['identity_sha256'],
              capacity=capacity,cpu_proof=proof,actual_cosmos_updates=0))
    print('EXACT_SEGMENTATION_CPU_ADMITTED',p['identity_sha256'],flush=True)


def final_audit():
    from .segments import checked
    from .audit import checkpoint
    p = checked()
    pointer = read(BASE/'training_gpu_completed.json')
    done(pointer['job'])
    assert sha(pointer['path']) == pointer['sha256']
    r = read(pointer['path'])
    assert r['plan'] == p['identity_sha256'] and r['step'] == 15000
    assert r['newly_retained_updates_including_qualification'] == 5000
    assert r['main_actual_update_calls'] == 4984 and r['main_total_actual_update_calls'] == 4985
    assert r['cold_boundary_next_update_exact'] and r['full_optimizer_rng_parameter_restore']
    assert r['physical_action_restore_exact'] and r['new_rollouts'] == 0
    results = []
    for entry,expectedstep in zip(r['segments'],(12500,15000)):
        assert sha(entry['path']) == entry['sha256']
        part = read(entry['path'])
        assert part['job'] == pointer['job'] and part['step'] == expectedstep
        assert part['plan'] == p['identity_sha256']
        assert sha(part['updates_path']) == part['updates_sha256']
        x = checkpoint(part['checkpoint'],p,expectedstep)
        assert x['coverage'] == part['coverage']
        del x
        results.append(part)
    assert len(results) == 2 and results[1]['attempt'] > results[0]['attempt']
    resume = read(r['cold_resume_receipt'])
    assert resume['full_parameters_optimizer_rng_exact'] and resume['loss_record_exact'] and resume['fresh_teacher']
    assert resume['step'] == 12501
    q = read(BASE/'qualification_verified.json')['results'][ARMS[1]]
    assert sha(q['updates_path']) == q['updates_sha256']
    assert sha(r['updates_path']) == r['updates_sha256']
    rows = [json.loads(x) for path in (q['updates_path'],r['updates_path']) for x in Path(path).read_text().splitlines()]
    assert len(rows) == 5000
    for actual,expected in zip(rows,p['schedule']):
        assert actual['step'] == expected['index']+1 and actual['key'] == expected['reference']['key']
        assert actual['weight'] == p['alignment_weight']
        assert all(math.isfinite(actual[k]) for k in ('action','auxiliary','gradient_norm'))
        assert actual['video'] is None or math.isfinite(actual['video'])
    expected_windows = sorted({x['reference']['key'] for x in p['schedule']})
    expected_episodes = sorted({x['window']['episode_index'] for x in p['schedule']})
    assert r['coverage']['windows'] == expected_windows and len(expected_windows) == 4880
    assert r['coverage']['episodes'] == expected_episodes and len(expected_episodes) == 308
    assert Counter(x['window']['task_index'] for x in p['schedule']) == Counter({i:500 for i in range(10)})
    assert all(x['window']['split'] == 'train' for x in p['schedule'])
    assert r['matched_native_reference'] == p['matched_native_endpoint']
    write(BASE/'training_verified.json',dict(audit_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],
          completed=True,result=r,checkpoint_fp32_optimizer_rng_sources_verified=True,
          exact_global_schedule_5000_verified=True,cold_next_update_verified=True,new_rollouts=0))
    print('SEGMENTED_NATIVE_KV_5000_VERIFIED',flush=True)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('admit','final'))
    args = parser.parse_args()
    {'admit':admit,'final':final_audit}[args.stage]()


if __name__ == '__main__':
    main()
