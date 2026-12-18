"""CPU-only provenance and resume audit of the already completed 5k model."""
import json
import math
from pathlib import Path
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import ROOT, now, sha, write

BASE = ROOT / 'alignment/v37'
OLD = ROOT / 'alignment/v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0'


def main():
    torch.set_num_threads(1)
    path = OLD / 'step_05000_locked.pt'
    actual = sha(path)
    assert actual == 'cac38f9c60a6f7a0831c1d8397eb16022d570233f48b91c813393934078dbc19'
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert payload['step'] == 5000
    assert payload['sources'] == source_identity()
    assert payload['initialization'] == json.loads((OLD / 'initialization.json').read_text())
    for relative, expected in payload['initialization']['dependency_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    assert payload['initialization']['mode'] == 'multilayer_baseline'
    assert payload['initialization']['action_parameters'] == 167287560
    assert all(torch.isfinite(tensor).all() for tensor in payload['parameters'].values())
    groups = payload['optimizer']['param_groups']
    assert [group['lr'] for group in groups] == [1e-4, 1e-5]
    for group in groups:
        assert tuple(group['betas']) == (.9, .95) and group['weight_decay'] == 1e-8
    train, validation = Windows('train'), Windows('validation')
    train_ids = {episode['episode_index'] for episode in train.episodes}
    val_ids = {episode['episode_index'] for episode in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    assert set(payload['coverage']['episodes']) == train_ids
    old_status = json.loads((OLD / 'status.json').read_text())
    assert old_status['status'] == 'completed' and old_status['resume_test']['passed']
    rows = [json.loads(line) for line in (OLD / 'updates.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(501, 5001))
    assert all(math.isfinite(row['action_loss']) and row['alignment_loss'] == 0 for row in rows)
    report = dict(status='completed', utc=now(), CPU_only=True, updates=0, new_rollouts=0,
        checkpoint=str(path), physical_checkpoint=str(path.resolve()), sha256=actual,
        size_bytes=path.stat().st_size, step=payload['step'], source_identity=payload['sources'],
        parameter_tensors=len(payload['parameters']), all_trainable_parameters_finite=True,
        full_action_and_bridge_parameters=167287560, optimizer_lrs=[group['lr'] for group in groups],
        optimizer_state_present=bool(payload['optimizer']['state']), RNG_present=sorted(payload['rng']),
        train_episodes=308, validation_episodes=71, validation_windows=142,
        train_validation_overlap=[], original_initialization=payload['initialization'],
        torch_checkpoint_version=payload['initialization']['torch_version'], torch_current=str(torch.__version__),
        selection='Preserve the original scratch-head baseline; increase training duration only',
        old_5k_clean='0/4 exposed development cases; not 0/30',
        old_validation='20 fixed windows; late improvement, no demonstrated plateau',
        qualification_required='16 exact resumed updates and next-update parameter/optimizer/RNG restoration on GPU')
    assert report['torch_checkpoint_version'] == report['torch_current']
    write(BASE / 'checkpoint_audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ['original_initialization', 'source_identity']}), flush=True)


if __name__ == '__main__':
    main()
