"""CPU provenance audit before continuing the preserved Theia500 checkpoint."""
import json
import math
from pathlib import Path
import torch

from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import ROOT, SHARED, now, sha, write

BASE = ROOT / 'alignment/v38'
OLD = ROOT / 'alignment/v6/outputs/full_data500_attempt0/agra_theia/seed0'


def main():
    torch.set_num_threads(1)
    prior = json.loads((ROOT / 'alignment/v6/evidence/closedloop_plan.json').read_text())
    model = next(model for model in prior['models'] if model['mode'] == 'agra_theia')
    path = Path(model['checkpoint'])
    assert path == OLD / 'step_00500_control_locked.pt'
    assert sha(path) == model['sha256'] == '0be75bc471ca1ce70534cd4eb2fbc8bcb1eea0159400c89ea5d48b123e3ea000'
    assert path.resolve().is_relative_to(SHARED)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert payload['step'] == 500 and payload['sources'] == source_identity()
    initial = payload['initialization']
    assert initial == json.loads((OLD / 'initialization.json').read_text())
    assert initial['mode'] == 'agra_theia' and initial['action_parameters'] == 167287560
    assert initial['video_trainable']
    for relative, expected in initial['dependency_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    baseline = json.loads((ROOT / 'alignment/v37/checkpoint_audit.json').read_text())['original_initialization']
    common = ['video_C0', 'seed', 'initial_action_and_bridge_sha256', 'action_parameters',
              'action_trainable_parameters', 'video_trainable', 'video_update', 'video_layers_zero_based',
              'extraction', 'memory_shape', 'time_groups', 'cameras', 'grid', 'rgb_alignment_offsets',
              'original_action_normalization', 'bridge', 'action_architecture', 'dependency_sha256', 'torch_version']
    for key in common:
        assert initial[key] == baseline[key], key
    assert all(torch.isfinite(value).all() for value in payload['parameters'].values())
    groups = payload['optimizer']['param_groups']
    assert [group['lr'] for group in groups] == [1e-4, 1e-5]
    assert all(tuple(group['betas']) == (.9, .95) and group['weight_decay'] == 1e-8 for group in groups)
    train, validation = Windows('train'), Windows('validation')
    train_ids = {episode['episode_index'] for episode in train.episodes}
    validation_ids = {episode['episode_index'] for episode in validation.episodes}
    assert len(train_ids) == 308 and len(validation_ids) == 71 and not train_ids & validation_ids
    assert set(payload['coverage']['episodes']) == train_ids
    rows = [json.loads(line) for line in (OLD / 'updates.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(1, 501))
    assert all(math.isfinite(row['action_loss']) and math.isfinite(row['alignment_loss']) for row in rows)
    teacher_assets = json.loads((ROOT / 'alignment/v6/evidence/theia_assets.json').read_text())
    for asset in teacher_assets:
        assert sha(asset['local_path']) == asset['sha256'], asset['local_path']
    weight = next(asset for asset in teacher_assets if asset['file'] == 'model.safetensors')
    assert Path(weight['local_path']).resolve().is_relative_to(SHARED)
    assert (ROOT / 'alignment/v6/cache').resolve().is_relative_to(SHARED)
    old_status = json.loads((OLD / 'status.json').read_text())
    assert old_status['status'] == 'completed' and old_status['resume_test']['passed']
    assert initial['torch_version'] == str(torch.__version__)
    write(BASE / 'checkpoint_audit.json', dict(status='completed', utc=now(), CPU_only=True,
        updates=0, new_rollouts=0, checkpoint=str(path), physical_checkpoint=str(path.resolve()),
        sha256=model['sha256'], size_bytes=path.stat().st_size, step=500,
        source_identity=payload['sources'], original_initialization=initial,
        parameter_tensors=len(payload['parameters']), full_head_parameters=167287560,
        matched_common_initialization_keys=common, train_episodes=308, validation_episodes=71,
        validation_windows=142, train_validation_overlap=[], teacher_assets=teacher_assets,
        teacher_label_cache=str((ROOT / 'alignment/v6/cache/theia').resolve()),
        old500_mean_action_FM=json.loads((OLD / 'validation_00500.json').read_text())['mean_action_loss'],
        old500_mean_alignment_cosine_loss=json.loads((OLD / 'validation_00500.json').read_text())['mean_alignment_loss'],
        old500_closedloop='0/4 clean and0/4 Plus exposed cases; control floor, not a teacher conclusion',
        comparison='Independent same-C0 lineage versus v37 full-head baseline; retain old500 treatment states, never inherit baseline parameters'))
    print(json.dumps(dict(status='completed', step=500, tensors=len(payload['parameters']),
        matched_C0_and_action_initialization=True, teacher_weight_and_cache_shared=True)), flush=True)


if __name__ == '__main__':
    main()
