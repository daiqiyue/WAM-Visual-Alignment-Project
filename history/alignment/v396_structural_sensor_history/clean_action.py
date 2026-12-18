"""Measure the frozen policy's action error on original clean frame history."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v6.data import Windows
from v218_proprio_memory_projection.screen import losses
from v390_directional_camera_attention import screen as baseline
from v395_causal_sensor_history import probe

from . import study


REFERENCE = study.BASE.parent / 'v394_future_noise_symmetry/GPU_7242002/completed.json'
PLAN = study.BASE / 'clean_action_plan.json'


def freeze():
    assert not PLAN.exists()
    study.checked()
    previous = probe.read(REFERENCE)
    assert len(previous['rows']) == 142 and previous['no_model_updates'] and previous['no_plus_inputs']
    files = [Path(__file__), study.PLAN, REFERENCE, study.BASE / 'CLEAN_ACTION_GPU.sbatch']
    p = dict(utc=now(), source_sha256={str(f): sha(f) for f in files}, windows=142,
             action_seed_rule='168000 plus fixed original validation index', optimizer_updates=0, plus_input_reads=0)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('CLEAN_HISTORY_ACTION_LOCK', p['identity_sha256'], flush=True)


@torch.no_grad()
def run():
    plan = probe.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in plan['source_sha256'].items())
    assert 'H100' in torch.cuda.get_device_name().upper()
    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    old, gallery = baseline.checked(), baseline.gallery.checked()
    source = probe.read(REFERENCE)
    out = study.BASE / f"clean_action_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = baseline.native.restored(out, old, gallery['source_checkpoint'], gallery)
    stamp = baseline.FrozenCheckpointFingerprint()
    original = stamp(rt.model)
    assert original == gallery['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    dataset = Windows('validation')
    rows = []
    cohorts = defaultdict(list)
    for row in source['rows']:
        index = row['index']
        item = dataset.get(index)
        assert item['episode_index'] == row['episode'] and item['split'] == 'validation'
        current, frame = item['current'], item['current_index']
        _, frames = dataset.episode(item['episode_index'])
        w = frames['image']
        assert frame >= 2 and np.array_equal(current.image, w[frame])
        median, structural = study.temporal_estimates(w[frame - 2:frame + 1])
        seed = 168000 + index
        native = rt.predict_action(current, seed)
        raw_error = losses(rt, native, item)
        np.testing.assert_array_equal(raw_error, row['base'])
        result = dict(native=dict(error=raw_error, changed=False))
        for name, image in zip(('median', 'structural'), (median, structural), strict=True):
            if np.array_equal(image, current.image):
                prediction = native
            else:
                obs = baseline.CurrentObservation(image, current.wrist_image, current.proprio, current.instruction)
                prediction = rt.predict_action(obs, seed)
            result[name] = dict(error=losses(rt, prediction, item), changed=not np.array_equal(prediction, native))
        rows.append(dict(index=index, episode=item['episode_index'], result=result))
        cohorts[item['episode_index']].append([v['error'] for v in result.values()])
        if len(rows) % 20 == 0:
            print('CLEAN_HISTORY_ACTIONS', len(rows), flush=True)
    assert len(rows) == 142 and len(cohorts) == 71 and original == stamp(rt.model)
    scores = np.asarray([np.mean(v, axis=0) for v in cohorts.values()]).mean(0)
    ratios = 100 * (scores / scores[0] - 1)
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], checkpoint=old['checkpoint'],
          cases=142, episodes=71, names=['native', 'median', 'structural'], scores=scores.tolist(),
          percent_change=ratios.tolist(), rows=rows, optimizer_updates=0, plus_inputs=0, original_reference_exact=True))
    print('CLEAN_HISTORY_ACTIONS_VERIFIED', scores.tolist(), ratios.tolist(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().operation]()
