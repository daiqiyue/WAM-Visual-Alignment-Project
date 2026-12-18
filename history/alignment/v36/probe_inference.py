"""Actual training-to-inference actions, plus IPC; no rollout or optimizer step."""
import gc
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from v6.data import Windows
from v7.evaluate import Policy
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from isolated_render import test_ipc_equivalence
from .inference import restore
from .runtime import SOURCES

BASE = ROOT / 'alignment/v36'


def main():
    allocation()
    plan = json.loads((BASE / 'inference_probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    out = BASE / 'inference_probe_attempt0'
    out.mkdir(exist_ok=False)
    write(out / 'plan.json', plan)
    for relative in plan['sources']:
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    status = dict(status='running', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], optimizer_updates=0, rollouts=0, sources={})
    write(out / 'status.json', status)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data = Windows('train')
    current = data.get(16)['current']
    started = time.monotonic()
    try:
        for source in SOURCES:
            old = BASE / 'outputs' / f'{source}_smoke16_attempt0/warm_theia/seed0'
            checkpoint = old / 'latest.pt'
            assert sha(checkpoint) == plan['models'][source]['checkpoint_sha256']
            assert sha(old / 'smoke_actions.npy') == plan['models'][source]['actions_sha256']
            folder = out / source
            folder.mkdir()
            runtime, contract = restore(folder, source, checkpoint, 16, qualification=True)
            expected = np.load(old / 'smoke_actions.npy', allow_pickle=False)
            actual = runtime.predict_action(current, 81)
            repeated = runtime.predict_action(current, 81)
            assert actual.shape == (8, 7) and np.isfinite(actual).all()
            assert np.array_equal(actual, expected), 'Training/inference physical actions changed'
            assert np.array_equal(actual, repeated)
            assert runtime.model.action_model.routing_trace == list(range(8)) * 4
            policy = Policy(runtime)
            ipc = test_ipc_equivalence(policy, folder)
            assert policy.calls == 0 and not policy.latencies
            status['sources'][source] = dict(**contract, training_inference_actions_exact=True,
                repeated_actions_exact=True, maximum_action_difference=float(np.abs(actual - expected).max()),
                physical_action_sha256=__import__('hashlib').sha256(actual.tobytes()).hexdigest(), IPC=ipc)
            write(out / 'status.json', status)
            del policy, runtime
            gc.collect()
            torch.cuda.empty_cache()
        status.update(status='completed', finished_utc=now(), elapsed_seconds=time.monotonic() - started)
        write(BASE / 'inference_probe_result.json', status)
    except Exception:
        import traceback
        status.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        write(out / 'status.json', status)


if __name__ == '__main__':
    main()
