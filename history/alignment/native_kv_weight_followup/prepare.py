"""Prepare CPU contracts now; admit execution only after the previous 140/report.

Does not submit GPU work. No result-dependent checkpoint, window, or seed choice.
"""

from argparse import ArgumentParser
import ast
import copy
from datetime import datetime, timezone
import os
from pathlib import Path

from .common import (BASE, ROOT, PREVIOUS, ARMS, checked, digest, done, read,
                     sha, storage_room, write)


def function_source(path, name):
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.dump(node, include_attributes=False)


def source_fidelity():
    exact = ('update.py', 'training.py', 'segments.py', 'audit.py', 'state_digest.py',
             'entry.py', 'test_cpu.py', 'final_state_audit.py', 'development_contract.json')
    proofs = {}
    for name in exact:
        assert (BASE/name).read_bytes() == (PREVIOUS/name).read_bytes(), name
        proofs[name] = sha(BASE/name)
    for name in ('fixture', 'final_audit'):
        assert function_source(BASE/'segment_cpu.py', name) == function_source(PREVIOUS/'segment_cpu.py', name)
    return dict(byte_identical_files=proofs, segment_fixture_and_final_audit_AST_exact=True,
                computational_code_unchanged=True, only_scientific_change='alignment_weight0.001_to0.01')


def checks():
    from native_kv_alignment_followup.segments import checked as previous_checked
    from .test_cpu import tests
    from .segment_cpu import fixture
    p = previous_checked()
    contract = read(PREVIOUS/'weight_scale_preview/conditional_followup.json')
    assert contract['identity_sha256'] == digest({k:v for k,v in contract.items() if k != 'identity_sha256'})
    assert contract['parent_training_plan'] == p['identity_sha256']
    assert contract['retained_new_updates'] == 5000
    science = read(BASE/'plan.json')
    assert science['identity_sha256'] == digest({k:v for k,v in science.items() if k != 'identity_sha256'})
    assert science['conditional_followup_sha256'] == sha(PREVIOUS/'weight_scale_preview/conditional_followup.json')
    assert science['new_weight'] == .01 and science['old_weight'] == .001
    assert science['frozen_endpoint'] == 15000
    split = {r['episode_index']:r for r in read(ROOT/'dataset_split_v3.json')['episodes']}
    training = {r['window']['episode_index'] for r in p['schedule']}
    assert len(p['schedule']) == 5000 and len(training) == 308
    assert all(r['index'] == 10000+i and r['window']['split'] == 'train'
               and split[r['window']['episode_index']]['split'] == 'train'
               for i,r in enumerate(p['schedule']))
    assert len({r['reference']['key'] for r in p['schedule']}) == 4880
    validation = read(ROOT/'alignment/v103_action_key_relation/plan.json')['samples']['validation']
    assert not training & {r['spec']['episode_index'] for r in validation}
    return dict(source_fidelity=source_fidelity(), original_update_fixture=tests(),
                exact_resume_fixture=fixture(), weight_scaling_fixture=weight_test(),
                train_episodes=308, unique_windows=4880, retained_new_updates=5000,
                parent_plan=p['identity_sha256'], new_cosmos_updates=0, new_rollouts=0)


def weight_test():
    """Exercise actual shared update with weight .01 and nonzero AdamW history."""
    import copy
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import torch
    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from . import update as impl
    from .test_cpu import Tiny, Data, Target, optimize, record
    row = dict(index=10000, window={}, reference=dict(key='fixture'))
    def forward(rt, memories, item, target):
        return rt.action_loss(memories, item), None if target is None else (memories[-1]-target).square().mean()
    torch.manual_seed(4517)
    rt = Tiny()
    opt = optimize(rt)
    with patch.object(impl, 'action_and_alignment', forward):
        for _ in range(3):
            impl.update(rt, opt, Data(), row, .001, Target())
        with TemporaryDirectory(prefix='kv-weight-cpu-') as temp:
            p = dict(identity_sha256='weight_scaling_fixture_only', sources={})
            receipt = save(Path(temp)/'state.pt.gz', rt, opt, 10003, {}, p)
            low_record = impl.update(rt, opt, Data(), row, .001, Target())
            low = record(rt, opt)
            load(receipt, rt, p, opt)
            high_record = impl.update(rt, opt, Data(), row, .01, Target())
            high = record(rt, opt)
            assert high_record['action'] == low_record['action']
            assert high_record['video'] == low_record['video']
            assert high_record['auxiliary'] == low_record['auxiliary']
            assert not same_values(low['parameters'], high['parameters'])
            load(receipt, rt, p, opt)
            replay = impl.update(rt, opt, Data(), row, .01, Target())
            assert replay == high_record and same_values(high, record(rt, opt))
    return dict(same_state_primary_and_auxiliary_raw_losses_exact=True,
                different_weight_changes_actual_parameter_update=True,
                weight_001_nonzero_moments_restore_next_update_exact=True,
                scope='CPU tiny fixture, not actual Cosmos qualification')


def prepare():
    assert not (BASE/'execution_plan.json').exists()
    from native_kv_alignment_followup.common import checked as previous_original
    from native_kv_alignment_followup.segments import checked as previous_segmented
    parent = previous_original()
    segmented = previous_segmented()
    proof = checks()
    proof['cpu_job'] = os.environ['SLURM_JOB_ID']
    write(BASE/'cpu_fixture_verified.json', proof)
    p = copy.deepcopy(parent)
    for name in ('identity_sha256', 'execution_recovery'):
        p.pop(name, None)
    p['utc'] = datetime.now(timezone.utc).isoformat()
    p['science_plan'] = read(BASE/'plan.json')['identity_sha256']
    p['alignment_weight'] = .01
    p['arms'] = list(ARMS)
    # Preserve parent provenance, and freeze all new executable sources.
    p['sources'] = dict(segmented['sources'])
    files = list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch'))
    files += [BASE/'plan.json', BASE/'cpu_fixture_verified.json', BASE/'development_contract.json',
              PREVIOUS/'segmented_plan.json', PREVIOUS/'results_review.py',
              PREVIOUS/'weight_scale_preview/conditional_followup.json']
    p['sources'].update({str(f.relative_to(ROOT)):sha(f) for f in files})
    assert p['schedule'] == parent['schedule']
    p['identity_sha256'] = digest(p)
    write(BASE/'execution_plan.json', p)
    segment = copy.deepcopy(p)
    segment.pop('identity_sha256')
    segment['sources'][str((BASE/'execution_plan.json').relative_to(ROOT))] = sha(BASE/'execution_plan.json')
    segment['segmentation'] = dict(original_plan=p['identity_sha256'],
          original_execution_sha256=sha(BASE/'execution_plan.json'),
          boundary_offset=2500, total_new_updates=5000, qualification_prefix_updates=16,
          additional_boundary_probe_updates_discarded=1, per_allocation_minutes=90,
          automatic_self_requeue_after_durable_boundary=True,
          science_fields_unchanged=True,
          actual_gpu_cold_next_update_verification_required=True,
          lifecycle_evidence=str(PREVIOUS/'segmentation/requeue_lifecycle_verified.json'),
          created_utc=datetime.now(timezone.utc).isoformat())
    segment['identity_sha256'] = digest(segment)
    write(BASE/'segmented_plan.json', segment)
    write(BASE/'prepared.json', dict(cpu_job=os.environ['SLURM_JOB_ID'],
          execution_plan=p['identity_sha256'], segmented_plan=segment['identity_sha256'],
          status='CPU_prepared_not_execution_admitted', new_optimizer_updates=0,
          GPU_jobs_submitted=0, parent_evaluation_still_required=True))
    print('WEIGHT_FOLLOWUP_CPU_PREPARED_NOT_ADMITTED', flush=True)


def admit():
    assert not (BASE/'admission.json').exists()
    prepared = read(BASE/'prepared.json')
    done(prepared['cpu_job'])
    p = checked(require_admission=False)
    assert p['identity_sha256'] == prepared['execution_plan']
    lifecycle = read(PREVIOUS/'segmentation/requeue_lifecycle_verified.json')
    done(lifecycle['audit_job'])
    assert lifecycle['actual_afterok_after_second_allocation']
    with storage_room() as capacity:
        write(BASE/'admission.json', dict(cpu_job=os.environ['SLURM_JOB_ID'], status='completed',
              execution_plan=p['identity_sha256'], segmented_plan=prepared['segmented_plan'],
              capacity=capacity, parent_evaluation_completed=True,
              source_and_coverage_checks=sha(BASE/'cpu_fixture_verified.json'),
              new_cosmos_updates=0, new_rollouts=0))
    print('WEIGHT_FOLLOWUP_EXECUTION_ADMITTED', flush=True)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'admit'))
    {'prepare':prepare, 'admit':admit}[parser.parse_args().stage]()


if __name__ == '__main__':
    main()
