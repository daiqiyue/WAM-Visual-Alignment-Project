"""CPU target-only references: does a constant template explain semantic loss?"""
import csv
import datetime
import json
import os
from pathlib import Path

from v18.training_common import ROOT, HERE as BASE, load_plan, read, sha, digest

HERE = Path(__file__).resolve().parent


def gate():
    training = load_plan(); plan = read(HERE / 'plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['training_plan_sha256'] == training['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return training, plan


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, plan = gate(); target = HERE / 'summary.json'; assert not target.exists()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    archive = torch.load(plan['features_path'], map_location='cpu', weights_only=True)
    index = read(plan['index_path']); records = index['samples']
    assert archive['plan_sha256'] == index['plan_sha256']
    assert archive['teacher_identity'] == index['teacher_identity']
    train = [r for r in records if r['split'] == 'train']
    validation = [r for r in records if r['split'] == 'validation']
    assert len(train) == 1987 and len(validation) == 20
    assert len({r['cache_key'] for r in records}) == len(archive['features']) == 2007
    train_episodes = {r['episode_index'] for r in train}; val_episodes = {r['episode_index'] for r in validation}
    assert len(train_episodes) == 308 and len(val_episodes) == 10 and not train_episodes & val_episodes
    counts = torch.zeros(10, dtype=torch.int64)
    total = torch.zeros(392, 768, dtype=torch.float64)
    tasks = torch.zeros(10, 392, 768, dtype=torch.float64)
    for start in range(0, len(train), 16):
        part = train[start:start+16]
        features = torch.cat([archive['features'][r['cache_key']].float() for r in part])
        assert features.shape == (len(part), 392, 768) and torch.isfinite(features).all()
        unit = F.normalize(features, dim=-1, eps=1e-6)
        total += unit.double().sum(0)
        for value, record in zip(unit, part):
            task = record['task_index']; assert 0 <= task < 10
            tasks[task] += value.double(); counts[task] += 1
    assert counts.sum().item() == 1987 and (counts > 0).all()
    spatial = (total / len(train)).float()
    task_spatial = (tasks / counts[:, None, None]).float()
    global_constant = F.normalize(spatial.mean(0, keepdim=True), dim=-1, eps=1e-6).expand(392, -1)
    spatial_template = F.normalize(spatial, dim=-1, eps=1e-6)
    layout = spatial.reshape(14, 28, 768)
    camera = torch.empty_like(layout)
    for start in [0, 14]:
        mean = F.normalize(layout[:, start:start+14].mean((0, 1)), dim=-1, eps=1e-6)
        camera[:, start:start+14] = mean
    fixed = dict(zero_prediction=torch.zeros_like(spatial), global_constant=global_constant,
                 camera_constant=camera.reshape(392, 768), spatial_template=spatial_template)
    rows = []
    for record in validation:
        target_features = archive['features'][record['cache_key']].float()
        predictions = dict(fixed)
        predictions['task_spatial_template'] = F.normalize(task_spatial[record['task_index']], dim=-1, eps=1e-6)
        for name, prediction in predictions.items():
            # Student projector outputs BF16 under CUDA autocast; match that prediction precision.
            prediction = prediction.to(torch.bfloat16).float().unsqueeze(0)
            loss = 1 - F.cosine_similarity(prediction, target_features, dim=-1, eps=1e-6)
            assert torch.isfinite(loss).all()
            image = loss.reshape(14, 28)
            rows.append(dict(reference=name, split='validation', sample=record['sample'],
                             task_index=record['task_index'], episode_index=record['episode_index'],
                             mean_loss=float(loss.mean()), external_loss=float(image[:, :14].mean()),
                             wrist_loss=float(image[:, 14:].mean()), target_cache_key=record['cache_key']))
    assert len(rows) == 100
    summaries = []
    for name in [*fixed, 'task_spatial_template']:
        part = [r for r in rows if r['reference'] == name]
        summaries.append(dict(reference=name, validation_windows=len(part), validation_episodes=10,
                              mean_loss=sum(r['mean_loss'] for r in part) / len(part),
                              external_loss=sum(r['external_loss'] for r in part) / len(part),
                              wrist_loss=sum(r['wrist_loss'] for r in part) / len(part)))
    assert next(r for r in summaries if r['reference'] == 'zero_prediction')['mean_loss'] == 1
    with (HERE / 'validation_reference_rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (HERE / 'validation_reference_means.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    result = dict(status='completed_CPU_target_only_constant_prediction_references', CPU_job=os.environ['SLURM_JOB_ID'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=plan['identity_sha256'],
                  training_windows=1987, training_episodes=308, validation_windows=20, validation_episodes=10,
                  task_counts=counts.tolist(), references=summaries, teacher_cache_sha256=plan['features_sha256'],
                  normalization='Average unit-normalized train targets in FP64, normalize predicted direction; BF16 prediction then FP32 1-cos, eps1e-6',
                  validation_used_to_fit_reference=False, episode_split_disjoint=True, new_GPU_jobs=0, new_rollouts=0,
                  policy_training_updates=0, teacher_encoding_calls=0, online_teacher=False,
                  no_templates_saved_as_policy=True, limits=plan['limits'])
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
