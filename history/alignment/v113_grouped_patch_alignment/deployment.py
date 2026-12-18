"""Restore the paired 5k policies for evaluation without any teacher input."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from v33.common import sha, write
from v92_checkpoint_io.checkpoint import load
from v111_scratch_multilayer_head.common import plan as reference_plan
from v111_scratch_multilayer_head.runtime import Runtime
from v112_fresh_head_evaluation.common import checked_plan
from wrappers.models import CurrentObservation

from .cohort import ARMS
from .model import GroupedPatchActionHead
from .train_pair import ASSETS, BASE, configuration


def restore_head(model, initialization, config, receipt, step, coverage):
    target = SimpleNamespace(model=model, initialization=initialization)
    state = load(receipt, target, config)
    assert state['step'] == step and state['coverage'] == coverage
    assert state['exact_training_resume_available'] and state['optimizer'] is not None
    own = dict(model.named_parameters())
    assert set(own) == set(state['parameters'])
    assert all(torch.equal(value.detach().cpu(), state['parameters'][name]) for name, value in own.items())
    return len(own)


def pinned_model(arm, config):
    assert arm in ARMS
    completed = json.loads((BASE / 'training_completed.json').read_text())
    assert completed['status'] == 'completed_matched_grouped_patch_GPU_training'
    job = completed['GPU_job']
    assert job.isascii() and job.isdigit()
    out = BASE / f'PAIR_{job}'
    assert json.loads((out / 'completed.json').read_text()) == completed
    assert sha(out / 'configuration.json') == completed['configuration_sha256']
    assert json.loads((out / 'configuration.json').read_text()) == config
    cache = completed['cache']
    assert json.loads((out / 'cache.json').read_text()) == cache
    assert cache['train_windows'] == 5000 and cache['val_windows'] == 142
    coverage = completed['coverage']
    assert coverage['clean_train_episodes'] == 308 and coverage['clean_train_windows'] == 5000
    assert coverage['update_count_per_arm'] == config['updates'] == 5000
    assert set(completed['model_receipts']) == set(ARMS)
    receipt = completed['model_receipts'][arm]
    assert Path(receipt['path']) == ASSETS / f'GPU_{job}' / f'{arm}_final5000.pt.gz'
    weight = json.loads((out / 'gradient_calibration.json').read_text())['weight']
    assert np.isfinite(weight) and weight > 0
    return receipt, coverage, cache, weight if arm == 'grouped_patch' else 0


def restore(out, arm):
    reference = reference_plan()
    config = configuration(reference)
    receipt, coverage, cache, weight = pinned_model(arm, config)
    execution, _ = checked_plan()
    runtime = Runtime(out, reference)
    runtime.model = GroupedPatchActionHead(reference['width'], seed=reference['head_seed']).cuda().eval()
    runtime.initialization = dict(runtime.initialization, version='v113_grouped_H17_policy_v1',
                                  experiment=config['identity_sha256'], arm=arm,
                                  alignment=arm == 'grouped_patch', cache=cache, alignment_weight=weight)
    count = restore_head(runtime.model, runtime.initialization, config, receipt, 5000, coverage)
    runtime.mode = f'v113_grouped_H17_{arm}'
    runtime.reference_cache = runtime.encoder.reference_cache
    runtime.teacher = None
    assert runtime.encoder.teacher is None and not runtime.reference_cache
    assert not any(value.requires_grad for value in runtime.encoder.model.parameters())
    first = execution['preflight_current_input']
    assert sha(first['path']) == first['sha256']
    with np.load(first['path'], allow_pickle=False) as item:
        assert set(item.files) == {'image', 'wrist_image', 'proprio', 'instruction'}
        current = CurrentObservation(item['image'], item['wrist_image'], item['proprio'], str(item['instruction'].item()))
    before = runtime.predict_action(current, 7)
    del runtime.model.patch_projector
    runtime.model.requires_grad_(False)
    after = runtime.predict_action(current, 7)
    assert before.shape == (8, 7) and np.isfinite(after).all() and np.array_equal(before, after)
    contract = dict(arm=arm, checkpoint_sha256=receipt['sha256'], checkpoint_step=5000,
                    restored_FP32_tensors=count, configuration_sha256=config['identity_sha256'],
                    teacher_absent=True, projector_removed=True, projector_removal_physical_actions_exact=True,
                    true_future_in_actor_input=False, frozen_C0=True, new_training_updates=0)
    write(Path(out) / 'inference_contract.json', contract)
    model = dict(arm=arm, step=5000, checkpoint=receipt['path'], sha256=receipt['sha256'])
    return runtime, contract, model
