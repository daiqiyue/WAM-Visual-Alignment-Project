"""Freeze the smallest clean reset/action evidence needed to test trajectory reconstruction."""

import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from v33.common import ROOT, digest, now, sha, write

from .link_drawer import OUT, SPLIT, URL
from .range_h5 import RangeFile


BASE = Path(__file__).resolve().parent
LOCK = BASE / 'reconstruction_plan.json'


def kept_actions(actions):
    keep = []
    for frame, action in enumerate(actions):
        still = np.linalg.norm(action[:6]) < 1e-4
        if not (still and (not keep or actions[keep[-1], 6] == action[6])):
            keep.append(frame)
    return keep


def freeze():
    assert not LOCK.exists()
    linkage, split = (json.loads(f.read_text()) for f in (OUT, SPLIT))
    assert linkage['split_sha256'] == sha(SPLIT) and linkage['raw_source'] == URL
    episodes = [r for name, count in (('train', 3), ('validation', 2))
                for r in sorted((r for r in linkage['rows'] if r['split']==name), key=lambda r:r['episode'])[:count]]
    assert len(episodes)==5 and all(len(r['candidates'])==1 for r in episodes)
    case_records = []
    with RangeFile(URL, byte_limit=32*1024**2) as streams, h5py.File(streams, 'r') as raw:
        for case in episodes:
            local = ROOT / case['parquet']
            assert sha(local) == case['parquet_sha256']
            commands = np.stack(pq.read_table(local, columns=['action']).to_pandas()['action'])
            selected = case['candidates'][0]
            group = raw['data'][selected['raw_demo']]
            raw_commands = group['actions'][:]
            ref_frames = kept_actions(raw_commands)
            filtered = raw_commands[ref_frames].copy()
            filtered[:, 6] = (1-filtered[:, 6])/2
            assert filtered.shape == commands.shape and np.max(np.abs(filtered-commands)) < 1e-6, case['episode']
            assert np.all(np.diff(ref_frames)>0)
            start = group['states'][0]
            assert start.ndim==1 and np.isfinite(start).all()
            cameras = {}
            for camera in ('image', 'wrist_image'):
                video = ROOT/'phase1/assets'/split['repo_id']/f"videos/chunk-000/observation.images.{camera}/episode_{case['episode']:06d}.mp4"
                cameras[camera] = dict(path=str(video.relative_to(ROOT)),sha256=sha(video))
            evidence = BASE / f"reset_inputs_{case['episode']}.npz"
            assert not evidence.exists()
            np.savez_compressed(evidence, clean_raw_initial_state=start, expert_actions=raw_commands[ref_frames], raw_frames=ref_frames)
            case_records.append(dict(episode=case['episode'], split=case['split'], raw_demo=selected['raw_demo'],
                               clean_steps=len(filtered), original_parquet=case['parquet'], parquet_sha256=case['parquet_sha256'],
                               existing_videos=cameras, source_input=str(evidence.relative_to(ROOT)), source_input_sha256=sha(evidence)))
        read_bytes = streams.downloaded
    sources = (Path(__file__), SPLIT, OUT, BASE/'range_h5.py', BASE/'reconstruct.py', BASE/'RECONSTRUCT_GPU.sbatch',
               ROOT/'alignment/v149_background_contact_replay/replay.py', ROOT/'phase1/vendor/LIBERO/libero/libero/envs/env_wrapper.py')
    plan = dict(utc=now(), official_source=URL, bytes_read=read_bytes, records=case_records,
                source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources},
                regeneration_reference='https://github.com/openvla/openvla/blob/0ebc5e333ee7a916813bf50db240f1af7ba1d295/experiments/robot/libero/regenerate_libero_dataset.py',
                settings=dict(seed=0,warmup_steps=10,source_image_rotation_degrees=180,no_op_motion_norm=1e-4),
                admission=dict(max_position_metres=.002,max_rotation_radians=.02,max_gripper_metres=.002,maximum_each_camera_sample_pixel_mae=4.),
                purpose='Physical telemetry can only be attached to existing clean observations after replay verification',
                test_or_plus_inputs=0,policy_training_updates=0,use_regenerated_pixels_for_training=False)
    plan['identity_sha256']=digest(plan)
    write(LOCK,plan)
    print(plan['identity_sha256'], read_bytes, [(r['episode'],r['split'],r['raw_demo']) for r in case_records])


if __name__ == '__main__':
    test=np.zeros((3,7)); test[-1,6]=1; test[1,0]=1e-3
    assert kept_actions(test)==[1,2]
    freeze()
