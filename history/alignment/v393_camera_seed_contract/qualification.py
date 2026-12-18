"""Reproduce the legacy defect and prove the corrected runtime on a real H100."""

from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, now, sha, write
from v365_camera_isolation import development as old
from v390_directional_camera_attention import screen
from v391_static_key_attention import screen as static
from v392_geometry_video_links import screen as geometry
from .policy import Policy


BASE = Path(__file__).resolve().parent


def trial(cls, runtime, current, audit, method=None):
    agent = cls.__new__(cls)
    agent.runtime = runtime
    agent.calls = 0
    agent.latencies = []
    agent.dest = agent.case_id = None
    agent.recipe = dict(arm=method.ARM, fraction=max(method.FRACTIONS)) if method else dict(arm='native_no_intervention', fraction=0.)
    agent.ipc_preflight_active = True
    assert agent.reset()['counter'] == 0
    actions, observed = [], []
    prepare = runtime.prepare_current

    def watch(obs, seed, *args, **kwargs):
        result = prepare(obs, seed, *args, **kwargs)
        data = result['z'][:, :, 1:].float().cpu().contiguous().numpy()
        observed.append(dict(seed=seed, returned_seed=result['seed'], future_noise_sha256=sha256(data.tobytes()).hexdigest()))
        return result

    no_intervention = SimpleNamespace(memory=lambda rt, obs, seed, arm, fraction: screen.native.memory(rt, obs, seed))
    with (patch.object(old, 'screen', method or no_intervention), patch.object(runtime, 'prepare_current', watch),
          patch.object(old.prior.locked, 'Policy', cls)):
        for chunk in range(4):
            assert agent.calls == chunk
            actions.append(agent.action(current, 7))
    assert agent.calls == len(observed) == len(agent.latencies) == 4
    audit.update(observed=observed, actions_sha256=[sha256(x.tobytes()).hexdigest() for x in actions],
                 measured_latency_seconds=agent.latencies)
    return actions


@torch.no_grad()
def run():
    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    design, spec = screen.checked(), screen.gallery.checked()
    dest = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    rt = screen.native.restored(dest, design, spec['source_checkpoint'], spec)
    stamp = screen.FrozenCheckpointFingerprint()
    fingerprint = stamp(rt.model)
    assert fingerprint == spec['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    obs = screen.observation(design['fixture'])
    assert obs['hashes'] == design['input_hashes']
    current = screen.CurrentObservation(*(obs[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    baseline = [rt.predict_action(current, seed) for seed in range(7, 11)]
    record = {}
    legacy = trial(old.Policy, rt, current, record.setdefault('legacy', {}))
    for rep in ('first', 'after_reset'):
        actions = trial(Policy, rt, current, record.setdefault(rep, {}))
        for a, b in zip(actions, baseline, strict=True):
            np.testing.assert_array_equal(a, b)
        rows = record[rep]['observed']
        assert [x['seed'] for x in rows] == list(range(7, 11))
        assert [x['returned_seed'] for x in rows] == list(range(7, 11))
        assert len({x['future_noise_sha256'] for x in rows}) == 4
    assert record['first']['observed'] == record['after_reset']['observed']
    old_rows = record['legacy']['observed']
    assert [x['seed'] for x in old_rows] == [7] * 4
    assert len({x['future_noise_sha256'] for x in old_rows}) == 1
    np.testing.assert_array_equal(legacy[0], baseline[0])
    corrupt_chunks = [i for i, (a, b) in enumerate(zip(legacy, baseline, strict=True)) if not np.array_equal(a, b)]
    assert corrupt_chunks and corrupt_chunks[0] >= 1
    for method in (screen, static, geometry):
        strength = max(method.FRACTIONS)
        observed = record.setdefault(method.ARM, {})
        actions = trial(Policy, rt, current, observed, method)
        for seed, value in zip(range(7, 11), actions, strict=True):
            memory = method.memory(rt, current, seed, method.ARM, strength)
            np.testing.assert_array_equal(value, screen.native.action(rt, current, seed, memory))
        assert observed['observed'] == record['first']['observed']
    from v34.evaluate_repair import test_ipc_equivalence

    transport = Policy.__new__(Policy)
    transport.runtime, transport.calls, transport.latencies = rt, 0, []
    transport.case_id = transport.dest = None
    transport.recipe = dict(arm=geometry.ARM, fraction=max(geometry.FRACTIONS))
    ipc_dir = dest / 'IPC'
    ipc_dir.mkdir()
    with (patch.object(old, 'screen', geometry), patch.object(old.prior.locked, 'Policy', Policy)):
        ipc = test_ipc_equivalence(transport, ipc_dir)
    assert ipc['passed'] and ipc['bitwise_equal_physical_actions']
    assert stamp(rt.model) == fingerprint
    out = dict(utc=now(), passed=True, checkpoint=design['checkpoint'], node=node['NodeList'], two_virtual_trials=2,
               source_policy_sha256=sha(BASE / 'policy.py'), legacy_source_sha256=sha(old.__file__),
               corrected_matches_native_noop=8, active_methods_match_direct=12, ipc=ipc, evaluator_patch_verified=True,
               legacy_different_action_chunks=corrupt_chunks,
               results=record, optimizer_updates=0, scored_rollouts=0)
    write(dest / 'seed_verified.json', out)
    print('REAL_SEED_CONTRACT_VERIFIED', corrupt_chunks, flush=True)


if __name__ == '__main__':
    run()
