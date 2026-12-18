"""Independent audit of full-clean paired attention objectives and locked endpoints."""
from argparse import ArgumentParser
import json
import math
import os
import subprocess
import torch
from v33.common import sha, write, now
from v6.checkpoint import source_identity
from v6.data import Windows
from v34.verify_training import same_values
from .common import BASE, ARMS, execution_plan, location


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', required=True, choices=ARMS); parser.add_argument('--target', required=True, type=int, choices=[5000, 10000, 15000, 20000])
    args = parser.parse_args(); torch.set_num_threads(1); identity = execution_plan()
    arm = args.arm; target = args.target; start = target - 5000; out = location(arm, target)
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == target
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'all_state_restore.json').read_text())['optimizer_RNG_nextupdate_exact']
    assert json.loads((out / 'label_free_inference.json').read_text())['teacher_not_called']
    endpoint = json.loads((out / 'locked_endpoint.json').read_text())
    assert endpoint['execution_plan_sha256'] == identity['identity_sha256']
    assert sha(endpoint['checkpoint']) == endpoint['sha256']
    selected = torch.load(endpoint['checkpoint'], map_location='cpu', weights_only=False)
    latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    assert selected['step'] == latest['step'] == target and len(selected['parameters']) == 340
    for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(selected[key], latest[key]), key
    assert selected['sources'] == source_identity()
    assert selected['initialization']['v65_execution_plan_sha256'] == identity['identity_sha256']
    assert selected['initialization']['teacher_alignment_layer'] == 17 and selected['initialization']['v64_arm'] == arm
    assert all(torch.isfinite(p).all() for p in selected['parameters'].values())
    assert all(group['lr'] == 1e-5 for group in selected['optimizer']['param_groups'])
    data, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in data.episodes}; val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(start + 1, target + 1))
    expected = set()
    for index in range(target):
        spec = data.spec(index); key = f"episode{spec['episode_index']}:frame{spec['frame']}"; expected.add(key)
        if index >= start:
            row = rows[index - start]
            assert row['sample'] == key and row['episode_index'] in train_ids and row['alignment_weight'] == .1
            assert row['attention_weight'] == identity['attention_weight']
            assert row['attention_contract']['state_prefix_tokens'] == 1 and row['attention_contract']['query_index'] == 3
            assert row['attention_contract']['keys'] == 784
            assert all(math.isfinite(row[k]) for k in ['action_loss', 'alignment_loss', 'attention_loss', 'CSA_attention_KL', 'uniform_attention_KL', 'grad_norm'])
    assert set(selected['coverage']['windows']) == expected and set(selected['coverage']['episodes']) == train_ids
    assert selected['coverage']['unique_windows'] == len(expected)
    if not start:
        assert json.loads((out / 'positive16_prefix_exact.json').read_text())['passed']
    else:
        assert json.loads((out / 'resume_origin.json').read_text())['step'] == start
    protocol = json.loads((out / 'protocol.json').read_text()); assert protocol['validation_indices'] == list(range(142))
    expected_samples = []
    for i in range(142):
        spec = validation.spec(i); expected_samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for path in sorted(out.glob('validation_*.json')):
        value = json.loads(path.read_text()); assert value['episodes'] == 71 and value['windows'] == 142
        assert [r['sample'] for r in value['samples']] == expected_samples
        for field in ['action_loss', 'alignment_loss', 'CSA_attention_KL', 'uniform_attention_KL']:
            measured = [r[field] for r in value['samples'] if r[field] is not None]
            assert measured and abs(sum(measured) / len(measured) - value['mean_' + field]) < 1e-10
        points.append(dict(step=int(path.stem.split('_')[-1]), **{k: v for k, v in value.items() if k != 'samples'}))
    required = set(range(start + 1000, target + 1, 1000)) | {start}
    if not start: required.add(2500)
    assert {p['step'] for p in points} == required
    cost = json.loads((out / 'teacher_training_cost.json').read_text())
    assert cost['feature_disk_writes'] == 0
    assert cost['Theia']['RAM_cache_entries'] <= 64 and cost['Theia']['no_live_teacher_model']
    assert cost['CSA']['RAM_cache_entries'] <= 64 and cost['CSA']['all_parameters_frozen']
    assert cost['CSA']['only_current_clean_RGB'] and cost['CSA']['teacher_used_only_for_loss']
    diagnostics = [r['diagnostics'] for r in rows if r.get('diagnostics')]
    assert len(diagnostics) == 1
    for name in ['weighted_attention_H17_gradient_norm', 'weighted_attention_video_LoRA_gradient_norm', 'weighted_attention_action_gradient_norm']:
        assert diagnostics[0][name] > 0
    raw = subprocess.check_output(['sacct', '-j', status['job_id'], '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    primary = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == status['job_id'])
    assert primary[1:3] == ['COMPLETED', '0:0']
    write(BASE / f'{arm}_endpoint_{target}_verified.json', dict(status='completed', utc=now(), arm=arm, target=target, start=start,
        execution_plan_sha256=identity['identity_sha256'], checkpoint=endpoint['checkpoint'], checkpoint_sha256=endpoint['sha256'],
        train_episodes=308, train_windows=len(expected), validation_episodes=71, validation_windows=142, points=points,
        all340_parameters_optimizer_RNG_nextupdate_verified=True, native_sampler_label_free=True,
        training_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], allocated_segment_GPU_seconds=int(primary[3]), teacher_cost_checkpoint_scope=cost, new_rollouts=0))


if __name__ == '__main__':
    main()
