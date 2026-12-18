"""CPU audit of an actual continuation; never accepts a merely queued segment."""
from argparse import ArgumentParser
import json
import math
import os

import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import SHARED, now, sha, write
from v34.verify_training import same_values
from v39.runtime import ARMS
from v33.common import ROOT
BASE = ROOT / 'alignment/v46'
from v39.train import plan as original_plan
from .train import location, continuation_plan, checkpoint


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--target', required=True, type=int, choices=[20016, 30000, 40000, 50000])
    args = parser.parse_args()
    torch.set_num_threads(1)
    original, continuation = original_plan(), continuation_plan()
    folder = location(args.arm, args.target)
    start = 20000 if args.target == 20016 else args.target - 10000
    status = json.loads((folder / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == args.target
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat']
    assert status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((folder / 'all_state_restore.json').read_text())['passed']
    origin = json.loads((folder / 'resume_origin.json').read_text())
    assert origin['step'] == start and origin['original_validation_exact']
    assert origin['sha256'] == sha(checkpoint(args.arm, start))
    locked = folder / f'step_{args.target:05d}_locked.pt'
    assert locked.resolve().is_relative_to(SHARED)
    assert locked.stat().st_ino == (folder / 'latest.pt').stat().st_ino
    state = torch.load(locked, map_location='cpu', weights_only=False)
    latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
    assert state['step'] == latest['step'] == args.target
    for key in ['parameters', 'optimizer', 'rng', 'initialization', 'coverage', 'sources']:
        assert same_values(state[key], latest[key]), key
    assert state['sources'] == source_identity()
    assert state['initialization']['v39_plan_sha256'] == original['identity_sha256']
    assert state['initialization']['projector_retained_for_inference']
    assert state['initialization']['action_parameters'] == 166957320
    assert len(state['parameters']) == 529
    assert sum(n.startswith('alignment_projector.') for n in state['parameters']) == 4
    assert all(torch.isfinite(v).all() for v in state['parameters'].values())
    assert [g['lr'] for g in state['optimizer']['param_groups']] == [1e-4, 1e-5]
    rows = [json.loads(x) for x in (folder / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(start + 1, args.target + 1))
    data, validation = Windows('train'), Windows('validation')
    train_ids = {x['episode_index'] for x in data.episodes}
    val_ids = {x['episode_index'] for x in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    windows = set()
    for index in range(args.target):
        spec = data.spec(index)
        sample = f"episode{spec['episode_index']}:frame{spec['frame']}"
        windows.add(sample)
        if index >= start:
            row = rows[index - start]
            assert row['sample'] == sample and row['episode_index'] in train_ids
            assert row['task_index'] == spec['task_index']
            assert row['alignment_weight'] == (.1 if args.arm == 'semantic_theia' else 0.)
            for key in ['action_loss', 'alignment_loss', 'grad_norm']:
                assert math.isfinite(row[key])
            if args.arm == 'semantic_control':
                assert row['alignment_loss'] == 0
    assert set(state['coverage']['windows']) == windows
    assert set(state['coverage']['episodes']) == train_ids
    assert state['coverage']['unique_windows'] == len(windows)
    samples = []
    for index in range(142):
        spec = validation.spec(index)
        samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for path in sorted(folder.glob('validation_*.json')):
        value = json.loads(path.read_text())
        assert value['windows'] == 142 and value['episodes'] == 71
        assert [r['sample'] for r in value['samples']] == samples
        assert abs(sum(r['action_loss'] for r in value['samples']) / 142 - value['mean_action_loss']) < 1e-12
        if args.arm == 'semantic_theia':
            assert abs(sum(r['alignment_loss'] for r in value['samples']) / 142 - value['mean_alignment_loss']) < 1e-12
        points.append(dict(step=int(path.stem.split('_')[-1]), action_FM=value['mean_action_loss'],
            alignment_cosine_loss=value.get('mean_alignment_loss')))
    expected = {start, args.target, *range((start // 2500 + 1) * 2500, args.target, 2500)}
    if start < args.target // 2 <= args.target:
        expected.add(args.target // 2)
    assert {p['step'] for p in points} == expected
    if start == 20000 and args.target != 20016:
        assert json.loads((folder / 'qualification_prefix_exact.json').read_text())['passed']
    if args.arm == 'semantic_theia':
        assert json.loads((folder / 'inference_without_label_teacher.json').read_text())['teacher_targets_never_called']
    assert sha(locked) == json.loads((folder / 'locked_endpoint.json').read_text())['sha256']
    write(BASE / f'{args.arm}_{args.target}_continuation_verified.json', dict(status='completed', utc=now(),
        arm=args.arm, target=args.target, start=start, segment_updates=len(rows),
        original_plan_sha256=original['identity_sha256'], continuation_plan_sha256=continuation['identity_sha256'],
        checkpoint=str(locked), checkpoint_sha256=sha(locked), checkpoint_bytes=locked.stat().st_size,
        initial_actor_sha256=state['initialization']['initial_action_and_bridge_sha256'],
        initial_projector_sha256=state['initialization']['initial_projector_sha256'],
        train_episodes=308, train_windows=len(windows), validation_episodes=71, validation_windows=142,
        validation_points=points, parameters_optimizer_RNG_exact=True, native_sampler_exact=True,
        teacher_absent_from_action_input=True, projector_retained=True, source_validation_exact=True,
        training_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], new_rollouts=0))


if __name__ == '__main__':
    main()
