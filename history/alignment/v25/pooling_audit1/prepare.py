"""Fix all40 pairs and both pooling statistics before loading the model."""
import ast
import json
import os
from datetime import datetime, timezone
import numpy as np
from pathlib import Path
from v25.gradient_audit1.common import gate
from v25.common import ROOT, sha, digest

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, _, previous, binding = gate(5000)
    # An exact structural counterexample, not evidence about real policies:
    # equal/opposite camera shifts disappear when all tokens are averaged.
    delta = np.zeros((1, 2, 14, 28, 8), dtype=np.float32)
    delta[:, :, :, :14, :] = 2
    delta[:, :, :, 14:, :] = -2
    groups = np.stack([delta[:, t, :, v*14:(v+1)*14].mean((1, 2))
                       for t in range(2) for v in range(2)], axis=1)
    assert np.array_equal(delta.mean((1, 2, 3)), np.zeros((1, 8), dtype=np.float32))
    assert np.array_equal(groups.mean(1), delta.mean((1, 2, 3)))
    assert float(np.mean(groups**2)) == 4 and float(np.mean(delta**2)) == 4
    sources = dict(training['sources'])
    for path in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')):
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='locked_readonly_pooling_energy_probe',
        CPU_preflight_job=os.environ['SLURM_JOB_ID'], created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], checkpoint_sha256=binding['checkpoint_sha256'],
        checkpoint_step=5000, validation_indices=previous['validation_indices'],
        domains=previous['domains'], windows=20, pairs=40, independent_episode_groups=10,
        source_of_inputs='same exact20 held-out windows and augmentation/noise seeds as completed gradient audit',
        model_mode='eval, actual native actor-memory construction; no action sampling or task loss',
        memory_shape=[1, 784, 2048], token_grid=[2, 14, 28],
        group_order=['T0_external', 'T0_wrist', 'future_latent_external', 'future_latent_wrist'],
        future_group='original Gaussian action-conditioning latent group, not real future RGB input',
        metrics=['E_patch=mean(delta_memory**2)', 'E_group=mean(four_group_delta_means**2)',
                 'E_global=mean(global_delta_mean**2)', 'global_to_group=E_global/E_group',
                 'group_to_patch=E_group/E_patch', 'cross_group_normalized=4*E_global/E_group-1',
                 'actual_global_LN_delta_energy', 'alternative_group_LN_delta_energy'],
        interpretation='Jensen ratios lie0..1; global_to_group below.25 indicates negative aggregate cross-group inner products, .25 can mean one active group and does not prove cancellation. The actual head applies LN after pooling; pre-LN energy reduction does not quantify information loss, classifier failure or action relevance. Alternative group-LN inputs are not a trained alternative head. No control-benefit claim.',
        CPU_counterexample=dict(passed=True, global_energy=0, group_energy=4, patch_energy=4,
                                claim='structural possibility only; not measured real-model evidence'),
        selection='all8 memories,all20 windows,both domains,fixed admitted0.1 checkpoint; no favorable selection',
        new_training_updates=0, new_rollouts=0, auto_launch_new_policy=False,
        save_full_multilayer_hidden_states=False, no_new_teacher_or_head=True, sources=sources, goal_achieved=False)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'evidence/plan.json').open('x') as stream:
        json.dump(plan, stream, indent=2)
    print({k:v for k,v in plan.items() if k != 'sources'}, flush=True)


if __name__ == '__main__':
    main()
