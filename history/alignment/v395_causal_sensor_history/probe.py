"""Replay locked native commands and measure causal sensor history at identical physics."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import cv2
import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
PACKAGE = ROOT / 'alignment/vendor/LIBERO-plus'
VENDOR = PACKAGE / 'libero/libero'
REFERENCE = ROOT / 'alignment/v184_query_free_wrist_policy/development/summary.json'
LEADS = (8, 16, 24, 32)


def causal_filter(frames):
    """Blend the three-frame sensor median only in locally stable external RGB."""
    image = frames[-1]
    assert len(frames) == 3
    assert all(value.shape == (256, 256, 3) and value.dtype == np.uint8 for value in frames)
    lows = [cv2.GaussianBlur(x.astype(np.float32), (9, 9), 2.0) for x in frames]
    changes = [np.abs(x - lows[-1]).mean(-1) for x in lows[:-1]]
    largest = np.maximum(*changes)
    stable = cv2.dilate(largest, np.ones((3, 3), dtype=np.uint8)) <= 3.0
    median = np.sort(np.stack(frames), axis=0)[1]
    blended = ((median.astype(np.uint16) + image.astype(np.uint16) + 1) // 2).astype(np.uint8)
    return median, np.where(stable[..., None], blended, image), stable


def fixture():
    full = np.zeros((256, 256, 3), dtype=np.uint8)
    current = full.copy()
    current[100:120, 100:120] = 110
    current[20, 20] = 16
    _, edited, stable = causal_filter([full, full, current])
    assert not stable[108, 108] and (edited[108, 108] == 110).all()
    assert stable[20, 20] and (edited[20, 20] == 8).all()
    _, untouched, _ = causal_filter([current] * 3)
    assert np.array_equal(untouched, current)


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    from v121_adapter_interpolation import evaluation
    from v160_control_change_replay.replay_pairs import record

    assert not PLAN.exists()
    fixture()
    _, protocol = evaluation.checked()
    canonical = {row['case_id']: row for row in protocol['cases']}
    old = read(REFERENCE)
    candidate = {row['case_id']: row for row in old['rows'] if row['arm'] == 'query_free_wrist_alignment'}
    cases = sorted(k for k, row in candidate.items() if row['category'] == 'Sensor Noise')
    assert len(candidate) == 140 and len(cases) == 40
    assert Counter(candidate[k]['task_index'] for k in cases) == {i: 4 for i in range(10)}
    rows = {key: record(candidate[key], canonical[key], protocol['identity_sha256']) for key in cases}
    assert all(item['steps'] > max(LEADS) for item in rows.values())
    sources = [REFERENCE, Path(__file__), evaluation.MANIFEST, VENDOR / 'envs/env_wrapper.py',
               ROOT / 'alignment/scripts/evaluate_plus.py', *BASE.glob('*.sbatch')]
    sources.append(ROOT / 'alignment/scripts/bind_egl_cuda.py')
    design = dict(utc=now(), protocol=protocol['identity_sha256'], symptoms='all original Sensor Noise development cases',
                  cases=rows, shards=[cases[i::4] for i in range(4)], observations=list(LEADS),
                  method='causal last three consecutive frames, external only, fixed low-pass motion gate and half-blend',
                  new_scored_rollouts=0, optimizer_updates=0, formal_input_reads=0,
                  sources={str(f): sha(f) for f in sorted(sources)})
    design['identity_sha256'] = digest(design)
    write(PLAN, design)
    print('SENSOR_HISTORY_LOCKED', design['identity_sha256'], len(rows), flush=True)


def checked():
    data = read(PLAN)
    assert data['identity_sha256'] == digest({k: v for k, v in data.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in data['sources'].items())
    assert data['new_scored_rollouts'] == data['optimizer_updates'] == data['formal_input_reads'] == 0
    return data


def images(observation):
    return tuple(np.ascontiguousarray(observation[key][::-1, ::-1]) for key in
                 ('agentview_image', 'robot0_eye_in_hand_image'))


def rmse(value, raw):
    return float(np.sqrt(np.mean((value.astype(np.float32) - raw.astype(np.float32)) ** 2)))


def replay(environment, row, out):
    import torch
    from robosuite.utils.transform_utils import quat2axisangle
    from v33.evaluate import array_hash

    def proprio(obs):
        return np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                               obs['robot0_gripper_qpos']]).astype(np.float32)

    case = row['case']
    spec = case['spec']
    key = case['case_id']
    assert row['actions_sha256'] == sha(row['actions']) and row['metadata_sha256'] == sha(row['metadata'])
    assert case['canonical_reference_sha256'] == sha(case['canonical_start_reference'])
    commands = np.load(row['actions'], allow_pickle=False)
    assert commands.shape == (row['steps'], 7)
    seed = spec['policy_seed']
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = environment(bddl_file_name=str(VENDOR / 'bddl_files/libero_10' / (spec['name'] + '.bddl')),
                      camera_heights=256, camera_widths=256)
    bddl = VENDOR / 'bddl_files/libero_10' / (spec['base_task_name'] + '.bddl')
    instruction = re.search(r'\(:language\s+(.*?)\)', bddl.read_text()).group(1)
    record = []
    frames, pristine = [], []
    asset = VENDOR / 'init_files/libero_10' / (spec['base_task_name'] + '.pruned_init')
    try:
        env.seed(seed)
        env.reset()
        states = torch.load(asset, map_location='cpu', weights_only=False)
        env.set_init_state(states[spec['init_state_id']])
        physical_step = env.env.step
        captured = []

        def tapped(action):
            result = physical_step(action)
            captured.append(images(result[0]))
            return result

        bundle = {}
        with patch.object(env.env, 'step', tapped):
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            first, wrist = images(obs)
            reference = read(case['canonical_start_reference'])
            assert dict(instruction=instruction, image_sha256=array_hash(first), wrist_sha256=array_hash(wrist),
                        proprio_sha256=array_hash(proprio(obs)),
                        post_warmup_simulator_state_sha256=array_hash(env.sim.get_state().flatten())) == reference, key
            captured.clear()
            for index, action in enumerate(commands[:max(LEADS)], 1):
                obs, _, done, _ = env.step(action.tolist())
                assert len(captured) == 1 and not done, (key, index)
                pure, pure_wrist = captured.pop()
                distorted, wrist = images(obs)
                assert np.array_equal(wrist, pure_wrist), (key, index)
                frames = [*frames[-2:], distorted]
                pristine = [*pristine[-2:], pure]
                if index not in LEADS:
                    continue
                middle, corrected, stable = causal_filter(frames)
                _, clean_edited, _ = causal_filter(pristine)
                record.append(dict(step=index, stable_fraction=float(stable.mean()),
                                   median_pixels=int(np.count_nonzero(np.any(middle != distorted, axis=-1))),
                                   edits=int(np.count_nonzero(np.any(corrected != distorted, axis=-1))),
                                   clean_edits=int(np.count_nonzero(np.any(clean_edited != pure, axis=-1))),
                                   raw_rmse=rmse(distorted, pure), median_rmse=rmse(middle, pure),
                                   gated_rmse=rmse(corrected, pure), clean_gated_rmse=rmse(clean_edited, pure)))
                for label, data in (('raw', pure), ('distorted', distorted), ('gated', corrected),
                                    ('wrist', wrist), ('proprio', proprio(obs))):
                    bundle[f'{label}_{index}'] = data
    finally:
        env.close()
    assert len(record) == len(LEADS)
    pixels = out / f'{key}.npz'
    np.savez_compressed(pixels, **bundle)
    noise = int(spec['name'].rsplit('_noise_', 1)[1])
    return dict(case=key, task=case['task_index'], noise=noise, original_success=row['success'],
                steps=record, archive_actions_sha256=row['actions_sha256'], canonical_start=True,
                pixel_receipt=str(pixels), pixel_receipt_sha256=sha(pixels))


def run(shard):
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v33.common import allocation
    import torch

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    fixture()
    design = checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_{shard}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    sys.path.insert(0, str(PACKAGE))
    bind_egl_to_current_cuda(out / 'binding')
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs import env_wrapper
    assert Path(env_wrapper.__file__).resolve() == (VENDOR / 'envs/env_wrapper.py').resolve()
    rows = []
    for key in design['shards'][shard]:
        rows.append(replay(OffScreenRenderEnv, design['cases'][key], out))
        write(out / 'progress.json', dict(rows=rows, total=len(design['shards'][shard])))
        print('CAUSAL_SENSOR_REPLAY', key, len(rows), flush=True)
    write(out / 'completed.json', dict(shard=shard, plan=design['identity_sha256'], node=node['NodeList'],
                                      rows=rows, new_scored_rollouts=0, optimizer_updates=0))


def audit(jobs):
    from v166_clean_object_motion_readout.probe import slurm_done

    design = checked()
    results = []
    for shard, job in enumerate(jobs):
        slurm_done(job)
        result = read(BASE / f'GPU_{job}_{shard}/completed.json')
        assert result['plan'] == design['identity_sha256'] and result['shard'] == shard
        assert [row['case'] for row in result['rows']] == design['shards'][shard]
        assert all(row['canonical_start'] and sha(row['pixel_receipt']) == row['pixel_receipt_sha256']
                   for row in result['rows'])
        results.extend(result['rows'])
    assert len({row['case'] for row in results}) == len(design['cases']) == 40
    groups = {}
    for noise_name, lo, hi in zip(('motion', 'gaussian', 'zoom', 'fog', 'glass'), (1, 11, 21, 31, 41), (10, 20, 30, 40, 50)):
        selection = [row for row in results if lo <= row['noise'] <= hi]
        values = [step for row in selection for step in row['steps']]
        groups[noise_name] = dict(cases=len(selection), windows=len(values),
                                  median_raw_rmse=float(np.median([s['raw_rmse'] for s in values])),
                                  median_temporal_rmse=float(np.median([s['median_rmse'] for s in values])),
                                  median_gated_rmse=float(np.median([s['gated_rmse'] for s in values])),
                                  median_clean_gated_rmse=float(np.median([s['clean_gated_rmse'] for s in values])),
                                  improved_gated=sum(s['gated_rmse'] < s['raw_rmse'] for s in values),
                                  worsened_gated=sum(s['gated_rmse'] > s['raw_rmse'] for s in values))
    write(BASE / 'verified.json', dict(plan=design['identity_sha256'], groups=groups, rows=results,
                                      new_scored_rollouts=0, optimizer_updates=0))
    print('CAUSAL_SENSOR_AUDITED', groups, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('shard', type=int, choices=range(4))
    sub.add_parser('audit').add_argument('jobs', nargs=4)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
