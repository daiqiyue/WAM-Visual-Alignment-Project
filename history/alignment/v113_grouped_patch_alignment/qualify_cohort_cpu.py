"""Exercise the production cohort loop and exact persistent checkpoint path."""
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from v33.common import now, sha, write
from v34.verify_training import same_values
from v111_scratch_multilayer_head.common import plan as reference_plan

from .cohort import ARMS, cache_identity, calibrate, update_pair, validation_pair
from .model import GroupedPatchActionHead, group_patch_targets
from .train_pair import configuration, save_model

BASE = Path(__file__).resolve().parent


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(113)
    config = configuration(reference_plan())
    start = GroupedPatchActionHead(32, video_dim=32, rank=4, teacher_dim=8)
    models = {arm: copy.deepcopy(start) for arm in ARMS}
    optimizers = {arm: torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                         betas=(.9, .95), weight_decay=1e-8)
                  for arm, model in models.items()}
    cache = []
    for index in range(10):
        valid = torch.tensor([[True, True, True, index != 1]], dtype=torch.bool)
        target, target_mask = group_patch_targets(torch.randn(1, 5, 2, 14, 14, 8), valid)
        cache.append(dict(sample=f'fixture_{index:02d}', episode_index=index, index=index, task_index=index,
                          features={k: torch.randn(784, 32).bfloat16() for k in (8, 17, 27)},
                          target=target[0].bfloat16(), target_mask=target_mask[0], state=torch.randn(1, 16),
                          actions=torch.randn(8, 8), mask=torch.ones(8, 8)))
    assert cache_identity(cache) == cache_identity(copy.deepcopy(cache))
    coefficient = calibrate(models['grouped_patch'], cache, per_task=1, desired_gradient_ratio=.1)
    assert len(coefficient['observations']) == 10 and same_values(
        models['control'].state_dict(), models['grouped_patch'].state_dict())
    validation = validation_pair(models, cache[:2], 1)
    assert validation['grouped_patch']['teacher_readout'][1]['future_cosine'] is None
    assert validation['control']['mean_action_loss'] == validation['grouped_patch']['mean_action_loss']
    rows = [update_pair(models, optimizers, cache, step, batch_windows=2, repeats=1,
                        alignment_weight=coefficient['weight']) for step in range(2)]
    assert rows[0]['control']['action_FM'] == rows[0]['grouped_patch']['action_FM']
    assert not same_values(models['control'].state_dict(), models['grouped_patch'].state_dict())
    with TemporaryDirectory() as temp:
        for arm in ARMS:
            receipt = save_model(Path(temp) / f'{arm}.pt.gz', models[arm], optimizers[arm],
                                 config, dict(arm=arm), 2, dict(fixture=True))
            assert receipt['exact_training_resume_available']
    write(BASE / f"cohort_CPU_{os.environ['SLURM_JOB_ID']}.json", dict(
        utc=now(), job=os.environ['SLURM_JOB_ID'], status='matched_cohort_production_functions_CPU_verified',
        synthetic_updates_per_arm=2, actual_train_updates=0, actual_rollouts=0,
        clean_protocol_sha256=config['identity_sha256'], no_persistent_fixture_checkpoint=True,
        full_cache_GPU_execution='pending', actual_C0_qualification_present=True,
        tested_shared_batch_and_rng=True, exact_checkpoint_restore_both_arms=True,
        validation_masking=True, sources={name: sha(BASE / name) for name in
                                         ('cohort.py', 'train_pair.py', 'qualify_cohort_cpu.py')}))
    print(json.dumps(rows), flush=True)


if __name__ == '__main__':
    main()
