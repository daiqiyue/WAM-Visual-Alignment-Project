"""Compare exact causal medians and a brightness-insensitive motion gate."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v395_causal_sensor_history import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
UPSTREAM = probe.BASE / 'verified.json'
FAMILIES = ('motion', 'gaussian', 'zoom', 'fog', 'glass')
ARMS = ('original', 'median', 'structural')


def temporal_estimates(frames):
    """Use the temporal median where normalized local edge structure is stable."""
    assert len(frames) == 3
    median = np.sort(np.stack(frames), axis=0)[1]
    descriptors = []
    for image in frames:
        gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        gradient = np.stack([cv2.Sobel(blurred, cv2.CV_32F, *axis, ksize=3, scale=.125)
                             for axis in ((1, 0), (0, 1))], -1)
        energy = cv2.blur(np.sum(gradient ** 2, axis=-1), (9, 9))
        descriptors.append(gradient / np.sqrt(energy[..., None] + 4.))
    variation = [np.linalg.norm(old - descriptors[-1], axis=-1) for old in descriptors[:-1]]
    largest = cv2.blur(np.maximum(*variation), (5, 5))
    stable = cv2.dilate(largest, np.ones((3, 3), dtype=np.uint8)) <= .40
    adjusted = np.where(stable[..., None], median, frames[-1])
    return median, adjusted


def fixture():
    prior = np.full((256, 256, 3), 66, dtype=np.uint8)
    prior[100:130, 95:125] = 155
    recent = prior + 10
    current = np.full_like(prior, 96)
    current[100:130, 108:138] = 183
    median, corrected = temporal_estimates([prior, recent, current])
    assert np.array_equal(corrected[20, 20], [76, 76, 76])
    assert np.array_equal(corrected[115, 137], current[115, 137])
    assert not np.array_equal(median[115, 137], corrected[115, 137])
    _, equal = temporal_estimates([current] * 3)
    assert np.array_equal(equal, current)


def freeze():
    assert not PLAN.exists()
    fixture()
    upstream = probe.checked()
    prior = probe.read(UPSTREAM)
    assert prior['plan'] == upstream['identity_sha256']
    assert len(prior['rows']) == len(upstream['cases']) == 40
    ordered = sorted(upstream['cases'])
    upstream_action = probe.BASE / 'action_paired_verified_20261122.json'
    sources = [Path(__file__), probe.PLAN, UPSTREAM, upstream_action, *sorted(BASE.glob('*.sbatch'))]
    design = dict(utc=now(), original_replay_plan=upstream['identity_sha256'], arms=ARMS,
                  cases=[ordered[::2], ordered[1::2]], observations=list(probe.LEADS), training_updates=0,
                  formal_inputs=0, new_scores=0, structural_threshold=.40,
                  sources={str(file): sha(file) for file in sources})
    design['identity_sha256'] = digest(design)
    write(PLAN, design)
    print('STRUCTURAL_HISTORY_LOCKED', design['identity_sha256'], flush=True)


def checked():
    p = probe.read(PLAN)
    assert all(sha(f) == h for f, h in p['sources'].items())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    return p


def captures(environment, archived, previous):
    """Reuse the exact original renderer, keeping only the two new observations."""
    frames_in_order = []
    original = probe.causal_filter

    def tap(frames):
        frames_in_order.append(tuple(frames))
        return original(frames)

    assert sha(previous['pixel_receipt']) == previous['pixel_receipt_sha256']
    with TemporaryDirectory(prefix='researcher_structural_replay_') as directory:
        with patch.object(probe, 'causal_filter', tap):
            result = probe.replay(environment, archived, Path(directory))
        assert result['case'] == previous['case'] and result['steps'] == previous['steps']
        with (np.load(result['pixel_receipt'], allow_pickle=False) as current,
              np.load(previous['pixel_receipt'], allow_pickle=False) as reference):
            assert set(current.files) == set(reference.files)
            for name in current.files:
                np.testing.assert_array_equal(current[name], reference[name])

    assert len(frames_in_order) == len(probe.LEADS) * 2
    return frames_in_order[::2]


def compare(model, baseline, archived, previous, frames_in_order):
    from v395_causal_sensor_history.action_readback import error

    path = Path(previous['pixel_receipt'])
    assert sha(archived['actions']) == archived['actions_sha256']
    executed = np.load(archived['actions'], allow_pickle=False)
    ref = probe.read(archived['case']['canonical_start_reference'])
    values = []
    with np.load(path, allow_pickle=False) as image_array:
        for index, frames in zip(probe.LEADS, frames_in_order, strict=True):
            raw, noisy, wrist, proprio = [image_array[f'{name}_{index}'] for name in
                                         ('raw', 'distorted', 'wrist', 'proprio')]
            np.testing.assert_array_equal(noisy, frames[-1])
            median, structural = temporal_estimates(frames)
            seed = archived['case']['spec']['policy_seed'] + index // 8

            def action(image):
                observation = baseline.CurrentObservation(image, wrist, proprio, ref['instruction'])
                return model.predict_action(observation, seed)

            noise_action = action(noisy)
            original = executed[index:index + 8].copy()
            original[:, 6] = original[:, 6] < 0
            np.testing.assert_array_equal(noise_action, original)
            raw_action = action(raw)
            row = {}
            for label, view in zip(ARMS, (noisy, median, structural), strict=True):
                commands = noise_action if np.array_equal(view, noisy) else action(view)
                row[label] = dict(rgb_rmse=probe.rmse(view, raw), action_error=error(commands, raw_action),
                                  gripper_delta=int(np.count_nonzero(commands[:4, 6] != raw_action[:4, 6])),
                                  image_changed=not np.array_equal(view, noisy),
                                  image_sha256=sha256(view.tobytes()).hexdigest())
            values.append(dict(step=index, seed=seed, original_distorted_action_exact=True, **row))
    return dict(case=previous['case'], task=previous['task'], noise=previous['noise'], windows=values)


def run(shard):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v33.common import allocation

    allocated = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, prior = checked(), probe.checked()
    assert p['original_replay_plan'] == prior['identity_sha256']
    fixture()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_{shard}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    sys.path.insert(0, str(probe.PACKAGE))
    bind_egl_to_current_cuda(out / 'binding')
    from libero.libero.envs import OffScreenRenderEnv, env_wrapper
    assert Path(env_wrapper.__file__).resolve() == (probe.VENDOR / 'envs/env_wrapper.py').resolve()
    from v390_directional_camera_attention import screen as baseline

    source, gallery = baseline.checked(), baseline.gallery.checked()
    runtime = baseline.native.restored(out, source, gallery['source_checkpoint'], gallery)
    stamp = baseline.FrozenCheckpointFingerprint()
    runtime_identity = stamp(runtime.model)
    assert runtime_identity == gallery['source_checkpoint']['fingerprint']
    runtime.model.eval().requires_grad_(False)
    orig_rows = {row['case']: row for row in probe.read(UPSTREAM)['rows']}
    rows = []
    with torch.no_grad():
        for key in p['cases'][shard]:
            historical = prior['cases'][key]
            frames = captures(OffScreenRenderEnv, historical, orig_rows[key])
            rows.append(compare(runtime, baseline, historical, orig_rows[key], frames))
            write(out / 'progress.json', dict(rows=rows))
            print('STRUCTURAL_SENSOR_ACTIONS', key, len(rows), flush=True)
    assert stamp(runtime.model) == runtime_identity
    write(out / 'completed.json', dict(plan=p['identity_sha256'], shard=shard, rows=rows,
                                      node=allocated['NodeList'], checkpoint=source['checkpoint'],
                                      effective_updates=0, artifact_scope='existing commands, paired diagnostic only'))


def audit(jobs):
    from v166_clean_object_motion_readout.probe import slurm_done

    p = checked()
    groups = defaultdict(list)
    verified = {}
    rows = []
    for shard, job in enumerate(jobs):
        slurm_done(job)
        path = BASE / f'GPU_{job}_{shard}/completed.json'
        result = probe.read(path)
        assert result['plan'] == p['identity_sha256'] and result['shard'] == shard and result['effective_updates'] == 0
        assert [r['case'] for r in result['rows']] == p['cases'][shard]
        rows.extend(result['rows'])
        verified[str(path)] = sha(path)
    assert len({r['case'] for r in rows}) == 40
    for row in rows:
        assert [w['step'] for w in row['windows']] == list(probe.LEADS)
        assert all(w['original_distorted_action_exact'] for w in row['windows'])
        groups[FAMILIES[(row['noise'] - 1) // 10]].append(row)
    measures = {}
    for label, examples in groups.items():
        measures[label] = {'cases': len(examples)}
        for arm in ARMS:
            rgb = [window[arm]['rgb_rmse'] for row in examples for window in row['windows']]
            errors = [[w[arm]['action_error'] for w in row['windows']] for row in examples]
            measures[label][arm] = dict(image_rmse_median=float(np.median(rgb)),
                                        action_rmse_case_equal=np.asarray(errors).mean((0, 1)).tolist())
    write(BASE / 'verified.json', dict(plan=p['identity_sha256'], utc=now(), cases=40, windows=160,
                                      stage='same-state mechanism only', by_family=measures,
                                      rows=rows, sources=verified, optimizer_updates=0, new_closedloop_scores=0))
    print('STRUCTURAL_HISTORY_AUDITED', measures, flush=True)


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    sub = args.add_subparsers(dest='operation', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('shard', type=int, choices=(0, 1))
    sub.add_parser('audit').add_argument('jobs', nargs=2)
    params = vars(args.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[params.pop('operation')](**params)
