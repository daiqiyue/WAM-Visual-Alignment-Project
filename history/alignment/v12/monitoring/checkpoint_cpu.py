"""Retain the latest already-written checkpoint, then inspect it on CPU.

Selection is the file present at audit start, never loss/rollout performance.
Hard-link before loading so a subsequent atomic training save cannot race it.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    out = BASE / 'outputs/full_data2000_attempt0/action_readout_consistency/seed0'
    source = (out / 'latest.pt').resolve(strict=True)
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assert source.is_relative_to(Path(config['checkpoints_root']))
    temporary = source.parent / f'.CPU_diagnostic_snapshot_{os.environ["SLURM_JOB_ID"]}_{time.time_ns()}.pt'
    assert not temporary.exists(); os.link(source, temporary)
    import torch
    torch.set_num_threads(1); assert not torch.cuda.is_initialized()
    saved = torch.load(temporary, map_location='cpu', weights_only=False)
    step = saved['step']; assert step in [250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    locked = source.parent / f'step_{step:05d}_CPU_diagnostic.pt'; assert not locked.exists()
    temporary.rename(locked)
    alias = out / locked.name; assert not alias.exists(); alias.symlink_to(locked)
    assert saved['initialization'] == json.loads((out / 'initialization.json').read_text())
    assert saved['initialization']['mode'] == 'action_readout_consistency'
    assert all(torch.isfinite(p).all() for p in saved['parameters'].values())
    moment_count = 0
    for state in saved['optimizer']['state'].values():
        for value in state.values():
            if torch.is_tensor(value): assert torch.isfinite(value).all(); moment_count += 1
    source_rows = (out / 'updates.jsonl').read_text(); source_rows = source_rows[:source_rows.rfind('\n') + 1]
    rows = [json.loads(s) for s in source_rows.splitlines()][:step]
    reference = [json.loads(s) for s in (ROOT / 'alignment/v8/outputs/full_data2000_attempt0/augmentation_only/seed0/updates.jsonl').read_text().splitlines()][:step]
    assert [r['step'] for r in rows] == list(range(1, step + 1))
    assert all(all(a[k] == b[k] for k in ['sample', 'task_index', 'episode_index']) for a, b in zip(rows, reference))
    assert set(saved['coverage']['episodes']) == {r['episode_index'] for r in rows}
    assert set(saved['coverage']['windows']) == {r['sample'] for r in rows}
    plan = json.loads((BASE / 'evidence/smoke_plan.json').read_text())
    for name, digest in plan['sources'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert not torch.cuda.is_initialized()
    result = dict(status='passed_finite_saved_training_checkpoint_CPU', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        CPU_job=os.environ['SLURM_JOB_ID'], step=step, checkpoint=str(locked), checkpoint_sha256=hashlib.sha256(locked.read_bytes()).hexdigest(),
        checkpoint_bytes=locked.stat().st_size, finite_parameter_tensors=len(saved['parameters']), finite_optimizer_tensors=moment_count,
        training_episodes=saved['coverage']['unique_episodes'], unique_windows=saved['coverage']['unique_windows'],
        original_control_sample_order_exact=True, all111_policy_sources_exact=True, CUDA_initialized=False,
        checkpoint_selection='latest completed atomic save observed BEFORE loading; no loss/outcome selection',
        inherited_C0_hash=saved['initialization']['C0'], checkpoint_requires_C0=True,
        full2000_completion=False, new_success_rate=None, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target = BASE / f'evidence/checkpoint_CPU_{step:05d}.json'; assert not target.exists()
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
