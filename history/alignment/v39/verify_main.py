"""Independent CPU audit of one completed5k bottleneck training endpoint."""
from argparse import ArgumentParser
import json
import math
import os

import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34.verify_training import same_values
from .runtime import BASE, ARMS
from .train import location, plan


def audit_plan():
    value = json.loads((BASE / 'main_review_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for path, expected in value['sources'].items():
        assert sha(ROOT / path) == expected, path
    return value


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    experiment, review = plan(), audit_plan()
    qualification = json.loads((BASE / 'qualification_verified.json').read_text())
    assert qualification['status'] == 'completed' and qualification['both_small_fits_improved']
    assert qualification['plan_sha256'] == experiment['identity_sha256']
    folder = location(args.arm, 'train5000')
    status = json.loads((folder / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == 5000
    assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
    assert status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((folder / 'all_state_restore.json').read_text())['passed']
    assert json.loads((folder / 'qualification_prefix_exact.json').read_text())['passed']
    path = folder / 'step_05000_locked.pt'
    assert path.resolve().is_relative_to(SHARED)
    assert path.stat().st_ino == (folder / 'latest.pt').stat().st_ino
    locked = torch.load(path, map_location='cpu', weights_only=False)
    latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
    assert locked['step'] == latest['step'] == 5000
    for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(locked[key], latest[key]), key
    assert locked['sources'] == source_identity()
    assert locked['initialization']['v39_plan_sha256'] == experiment['identity_sha256']
    assert locked['initialization']['projector_retained_for_inference']
    assert all(torch.isfinite(value).all() for value in locked['parameters'].values())
    assert any(name.startswith('alignment_projector.') for name in locked['parameters'])
    assert [g['lr'] for g in locked['optimizer']['param_groups']] == [1e-4, 1e-5]
    assert json.loads((folder / 'action_reads_projector.json').read_text())['action_gradient_projector_norm'] > 0
    if args.arm == 'semantic_theia':
        assert json.loads((folder / 'inference_without_label_teacher.json').read_text())['teacher_targets_never_called']
    rows = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(1, 5001))
    dataset, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in dataset.episodes}
    val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    expected_windows = set()
    for row in rows:
        spec = dataset.spec(row['step'] - 1)
        expected = f"episode{spec['episode_index']}:frame{spec['frame']}"
        assert row['sample'] == expected and row['episode_index'] in train_ids
        assert row['task_index'] == spec['task_index']
        assert row['alignment_weight'] == (.1 if args.arm == 'semantic_theia' else 0.)
        for key in ['action_loss', 'alignment_loss', 'grad_norm']:
            assert math.isfinite(row[key]), (row['step'], key)
        if args.arm == 'semantic_control':
            assert row['alignment_loss'] == 0
        expected_windows.add(expected)
    assert set(locked['coverage']['episodes']) == train_ids
    assert set(locked['coverage']['windows']) == expected_windows
    assert locked['coverage']['unique_windows'] == len(expected_windows)
    samples = []
    for index in range(142):
        spec = validation.spec(index)
        samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for item in sorted(folder.glob('validation_*.json')):
        value = json.loads(item.read_text())
        assert value['episodes'] == 71 and value['windows'] == 142
        assert [r['sample'] for r in value['samples']] == samples
        assert abs(sum(r['action_loss'] for r in value['samples']) / 142 - value['mean_action_loss']) < 1e-12
        points.append(dict(step=int(item.stem.split('_')[-1]), action_FM=value['mean_action_loss'],
            alignment_cosine_loss=value.get('mean_alignment_loss')))
    assert [point['step'] for point in points] == [0, 2500, 5000]
    assert sha(path) == json.loads((folder / 'locked_endpoint.json').read_text())['sha256']
    write(BASE / f'{args.arm}_5000_verified.json', dict(status='completed', utc=now(),
        arm=args.arm, target=5000, plan_sha256=experiment['identity_sha256'], review_plan_sha256=review['identity_sha256'],
        checkpoint=str(path), checkpoint_sha256=sha(path), checkpoint_bytes=path.stat().st_size,
        parameters_optimizer_RNG_exact=True, independent_C0_main_prefix_exact=True,
        initial_actor_sha256=locked['initialization']['initial_action_and_bridge_sha256'],
        initial_projector_sha256=locked['initialization']['initial_projector_sha256'],
        action_parameters=locked['initialization']['action_parameters'],
        projector_is_action_input=True, native4step8action_verified=True,
        label_teacher_never_called_during_native_sampling=True,
        train_episodes=308, train_windows=len(expected_windows), validation_episodes=71, validation_windows=142,
        validation_points=points, training_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], new_rollouts=0))


if __name__ == '__main__':
    main()
