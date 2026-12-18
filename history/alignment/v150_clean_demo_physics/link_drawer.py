"""Test whether official raw drawer states can be linked to the existing clean demos."""

from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from v33.common import ROOT, now, sha, write

from .range_h5 import RangeFile


BASE = Path(__file__).resolve().parent
OUT = BASE / 'drawer_link_audit.json'
SPLIT = ROOT / 'dataset_split_v3.json'
REVISION = 'f13aa24a3da8c43c7225569f28c562979fa0e35a'
FILENAME = 'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5'
URL = f'https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{REVISION}/libero_10/{FILENAME}'
INSTRUCTION = 'put the black bowl in the bottom drawer of the cabinet and close it'


def key(actions):
    # Teleoperation values are stored at different float precisions in the two releases.
    return [tuple(row) for row in np.rint(actions.astype('float64') * 1e6).astype('int64')]


def subsequence(source, needed):
    indices = []
    current = iter(needed)
    wanted = next(current, None)
    for i, sample in enumerate(source):
        if wanted == sample:
            indices.append(i)
            wanted = next(current, None)
            if wanted is None:
                return indices
    return indices


def metrics(left, right):
    position = np.linalg.norm(left[:, :3] - right[:, :3], axis=-1)
    orientation = (Rotation.from_rotvec(left[:, 3:6]).inv() * Rotation.from_rotvec(right[:, 3:6])).magnitude()
    gripper = np.abs(left[:, 6:] - right[:, 6:]).max(axis=-1)
    return {kind: dict(median=float(np.median(v)), p95=float(np.quantile(v, .95)), max=float(np.max(v)))
            for kind, v in [('position_metres', position), ('orientation_radians', orientation), ('gripper_metres', gripper)]}


def compare_poses(group, indices, proprio):
    observations = np.c_[group['obs/ee_states'][:], group['obs/gripper_states'][:]]
    assert observations.shape[1] == 8 and np.isfinite(observations).all() and np.isfinite(proprio).all()
    evidence = {}
    for offset in (-1, 0, 1):
        frames = np.asarray(indices) + offset
        mask = (frames >= 0) & (frames < len(observations))
        evidence[str(offset)] = dict(rows=int(mask.sum()), **metrics(observations[frames[mask]], proprio[mask]))
    return evidence


def run():
    import json

    assert not OUT.exists()
    split = json.loads(SPLIT.read_text())
    archive = ROOT/'phase1/assets'/split['repo_id']/'data/chunk-000'
    local = []
    for info in sorted(split['episodes'], key=lambda r: r['episode_index']):
        if info['instruction'] != INSTRUCTION:
            continue
        filename = archive/f"episode_{info['episode_index']:06d}.parquet"
        table = pq.read_table(filename, columns=['action', 'observation.state']).to_pandas()
        action, proprio = (np.stack(table[k]) for k in ('action', 'observation.state'))
        assert action.shape == (info['length'], 7) and proprio.shape == (info['length'], 8)
        assert np.isin(action[:, 6], [0, 1]).all()
        local.append(dict(info=info, parquet=str(filename.relative_to(ROOT)), sha256=sha(filename),
                          action=action, proprio=proprio, keys=key(action), possibilities=[]))
    assert len(local) == 35 and {r['info']['split'] for r in local} == {'train', 'validation'}
    with RangeFile(URL, byte_limit=128*1024**2) as stream, h5py.File(stream, 'r') as raw:
        bank = raw['data']
        assert len(bank) == 50
        for name in sorted(bank, key=lambda d: int(d.split('_')[1])):
            group = bank[name]
            action = group['actions'][:]
            assert action.ndim == 2 and action.shape[1] == 7 and np.isin(action[:, 6], [-1, 1]).all()
            action[:, 6] = (1-action[:, 6])/2
            raw_keys = key(action)
            for r in local:
                original = r['keys']
                indices = subsequence(raw_keys, original)
                if len(indices) != len(original):
                    continue
                reverse = subsequence(raw_keys[::-1], original[::-1])
                latest = [len(raw_keys)-ix-1 for ix in reversed(reverse)]
                residual = float(np.abs(r['action']-action[indices]).max())
                assert residual < 1e-6
                r['possibilities'].append(dict(raw_demo=name, raw_length=len(action), frames=indices, ambiguous_rows=sum(
                    i != j for i, j in zip(indices, latest, strict=True)), command_max_absolute_error=residual,
                    timestamp_candidate_pose=compare_poses(group, indices, r['proprio'])))
            if int(name.split('_')[1]) % 10 == 9:
                print('OFFICIAL_DRAWER_DEMOS_READ', name, stream.downloaded, flush=True)
        info = dict(bytes_read=stream.downloaded, remote_file_bytes=stream.size)
    rows = [dict(episode=r['info']['episode_index'], split=r['info']['split'], length=r['info']['length'],
                 parquet=r['parquet'], parquet_sha256=r['sha256'], candidates=r['possibilities']) for r in local]
    matched_raw = [r['candidates'][0]['raw_demo'] for r in rows if len(r['candidates']) == 1]
    assert len(matched_raw) == len(set(matched_raw)), 'Two local demos matched one raw episode'
    # Matching command sequences is necessary but insufficient for physical supervision.
    # The 2 mm p95 screen is fixed before running and requires a later pixel/physical replay check.
    pose_candidate = [r['episode'] for r in rows if len(r['candidates']) == 1 and
                      any(v['position_metres']['p95'] <= .002 for v in r['candidates'][0]['timestamp_candidate_pose'].values())]
    summary = {name: dict(episodes=sum(r['split']==name for r in rows),
                         unique_action_match=sum(r['split']==name and len(r['candidates'])==1 for r in rows),
                         possible_pose_match=sum(r['split']==name and r['episode'] in pose_candidate for r in rows))
               for name in ('train', 'validation')}
    write(OUT, dict(utc=now(), raw_source=URL, split_sha256=sha(SPLIT), script_sha256=sha(__file__),
          scope=INSTRUCTION, download=info, summary=summary, matched_raw=dict(Counter(matched_raw)),
          pose_candidate_episodes=pose_candidate, no_physics_targets_created=True, no_Plus_train_or_validation_read=True,
          no_policy_updates=True, new_rollouts=0, rows=rows))
    print(summary, info, flush=True)


if __name__ == '__main__':
    assert subsequence(['a', 'b', 'c', 'b'], ['b', 'c']) == [1, 2]
    assert subsequence(['a', 'b', 'c', 'b'], ['b', 'b', 'c']) == [1, 3]
    run()
