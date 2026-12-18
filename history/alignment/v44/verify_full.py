"""Audit actual full-data updates, all142 validation rows and locked restoration."""
from argparse import ArgumentParser
import json
import math
import os
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v34.verify_training import same_values
from .common import BASE, now, plan, location, sha, write
from .full_driver import execution_plan


def main():
    parser = ArgumentParser(); parser.add_argument('--target', required=True, type=int, choices=[5000,10000,15000,20000])
    args = parser.parse_args(); torch.set_num_threads(1); identity, execution = plan(), execution_plan()
    folder = location('delta', f'full{args.target}'); start = args.target - 5000
    status = json.loads((folder / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == args.target
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8))*4
    assert json.loads((folder / 'all_state_restore.json').read_text())['passed']
    assert json.loads((folder / 'inference_no_label_teacher.json').read_text())['teacher_never_called']
    assert json.loads((BASE / 'qualification_verified.json').read_text())['status'] == 'completed'
    protocol = json.loads((folder / 'protocol.json').read_text())
    assert protocol['validation_indices'] == list(range(142)) and protocol['execution_plan_sha256'] == execution['identity_sha256']
    locked = folder / f'step_{args.target:05d}_locked.pt'
    selected = torch.load(locked, map_location='cpu', weights_only=False)
    latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
    assert selected['step'] == latest['step'] == args.target
    for field in ['parameters','optimizer','rng','coverage','initialization','sources']:
        assert same_values(selected[field], latest[field]), field
    assert selected['sources'] == source_identity()
    assert selected['initialization']['v44_plan_sha256'] == identity['identity_sha256']
    assert selected['initialization']['v44_arm'] == 'delta' and selected['initialization']['teacher_alignment_layer'] == 17
    assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
    assert all(group['lr'] == 1e-5 for group in selected['optimizer']['param_groups'])
    data, validation = Windows('train'), Windows('validation')
    training_ids = {e['episode_index'] for e in data.episodes}; validation_ids = {e['episode_index'] for e in validation.episodes}
    assert len(training_ids) == 308 and len(validation_ids) == 71 and not training_ids & validation_ids
    rows = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(start+1,args.target+1))
    expected = set(); coefficient = json.loads((BASE / 'calibration.json').read_text())['coefficient']
    for index in range(args.target):
        spec = data.spec(index); sample = f"episode{spec['episode_index']}:frame{spec['frame']}"; expected.add(sample)
        if index >= start:
            row = rows[index-start]; assert row['sample'] == sample and row['episode_index'] in training_ids
            assert row['delta_weight'] == coefficient and row['alignment_weight'] == .1
            assert all(math.isfinite(row[key]) for key in ['action_loss','alignment_loss','delta_loss','zero_change_loss','grad_norm'])
    assert set(selected['coverage']['windows']) == expected and set(selected['coverage']['episodes']) == training_ids
    assert selected['coverage']['unique_windows'] == len(expected)
    if not start: assert json.loads((folder / 'prefix_exact.json').read_text())['passed']
    else: assert json.loads((folder / 'resume_origin.json').read_text())['step'] == start
    samples = []
    for i in range(142):
        spec = validation.spec(i); samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for path in sorted(folder.glob('validation_*.json')):
        value = json.loads(path.read_text()); assert value['episodes'] == 71 and value['windows'] == 142
        assert [r['sample'] for r in value['samples']] == samples
        for field in ['action_loss','alignment_loss','delta_loss','zero_change_loss']:
            assert abs(sum(r[field] for r in value['samples'])/142-value['mean_'+field]) < 1e-10
        points.append(dict(step=int(path.stem.split('_')[-1]), **{k:v for k,v in value.items() if k!='samples'}))
    assert {p['step'] for p in points} == ({0,2500,5000} if args.target == 5000 else {args.target})
    endpoint = json.loads((folder / 'locked_endpoint.json').read_text()); assert sha(locked) == endpoint['sha256']
    write(BASE / f'endpoint_{args.target}_verified.json', dict(status='completed', utc=now(), target=args.target,
        plan_sha256=identity['identity_sha256'], execution_plan_sha256=execution['identity_sha256'],
        checkpoint=str(locked), checkpoint_sha256=endpoint['sha256'], train_episodes=308, train_windows=len(expected),
        validation_episodes=71, validation_windows=142, points=points, full_state_native_sampler_verified=True,
        coefficient=coefficient, training_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], new_rollouts=0))


if __name__ == '__main__': main()
