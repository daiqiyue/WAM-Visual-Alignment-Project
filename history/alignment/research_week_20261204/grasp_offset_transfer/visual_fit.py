"""Fit a clean-only location likelihood in the gripper coordinate frame."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import softmax
import torch
from transformers import Dinov2WithRegistersModel

from research_week_20261204.scene_visual.validate import RangeFile, labels
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.local_grasp_likelihood.geometry import fit, predict, project
from research_week_20261204.grasp_handoff.model import read, sha
from v246_pregrasp_target_localization.recover_and_compare import DINO
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v499_authorized_ice_evaluation.dispatch import live_allocation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OFFSETS = np.asarray(list(product(np.arange(-2, 3) * .015, repeat=3)))
CAMERAS = ('external', 'wrist')
IMAGE_KEYS = ('agentview_rgb', 'eye_in_hand_rgb')


def setup():
    alloc = live_allocation()
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return alloc


class Vision:
    def __init__(self):
        self.model, info = Dinov2WithRegistersModel.from_pretrained(
            str(DINO), local_files_only=True, output_loading_info=True,
        )
        assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
        self.model.eval().requires_grad_(False).cuda()
        self.projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 8
        self.out = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5

    @torch.no_grad()
    def grid(self, images):
        obs = SimpleNamespace(image=images[0], wrist_image=images[1])
        return (teacher_grid(self.model, obs, self.projection) @ self.out).reshape(2, 14, 14, 32).cpu().numpy()


def locations(anchor, pose):
    rel = np.asarray(anchor) + OFFSETS
    return rel, pose[:3] + Rotation.from_rotvec(pose[3:6]).apply(rel)


def design(grid, anchor, pose, calibration):
    _, world = locations(anchor, pose)
    return features(grid, pose, calibration, world)


def descriptors(pose):
    r = Rotation.from_rotvec(pose[3:6]).as_matrix()
    return np.r_[pose[:3], r[:, :2].ravel(), pose[6:8]]


def score_parameters(models, group, grid, pose, cal, donor):
    model = models['groups'][group]
    pts, world = locations(model['anchor'], pose)
    x = features(grid, pose, cal, world)
    prior = np.asarray(model['prior'])
    vectors = np.asarray(model['proprio'])
    truth = np.asarray(model['labels'])
    scale = np.asarray(model['scale'])
    delta = (vectors - descriptors(pose)) / scale
    indexes = np.argsort(np.square(delta).sum(1), kind='stable')[:5]
    vals = dict(donor=np.asarray(donor), prior=prior @ pts, proprio=truth[indexes].mean(0))
    for k in ('dino', 'shuffled'):
        vals[k] = predict(x, prior, models[k]) @ pts
    evidence = {cam: int(project(world, pose, cal, cam)[1].sum()) for cam in CAMERAS}
    return {k: p.tolist() for k, p in vals.items()}, evidence


def load_calibration():
    path = ROOT / 'alignment/v142_projected_grasp/completed.json'
    all_cal = read(path)['camera_calibration']
    split = read(ROOT / 'dataset_split_v3.json')['episodes']
    tasks = {r['task_index']: r['instruction'] for r in split if r['split'] == 'train'}
    return {t: all_cal[instruction]['geometry'] for t, instruction in tasks.items()}


def collect(bank):
    receipt = read(bank / 'verified.json')
    assert sha(HERE / 'protocol.md') == receipt['protocol']
    assert read(HERE / 'CPU_7572758/verified.json')['visual_fit_gate']
    model = Vision()
    examples = defaultdict(list)
    specs = labels.checked()['tasks']
    sources = {}
    seen = set()
    for task in range(10):
        path = bank / f'task_{task}/records.json'
        assert sha(path) == receipt['assets'][str(path)]
        source = read(path)
        spec = specs[str(task)]
        records = {r['episode']: r for r in spec['records']}
        if not source['records']:
            continue
        with RangeFile(spec['url'], byte_limit=384 * 1024**2) as stream, h5py.File(stream, 'r') as db:
            for e, events in sorted(source['records'].items(), key=lambda x: int(x[0])):
                episode = int(e)
                row = records[episode]
                assert row['split'] == 'train' and episode in source['train_ids']
                demo = db['data'][row['raw_demo']]
                seen.add(episode)
                for event in events:
                    frame = event['start']
                    rgb = [np.ascontiguousarray(demo[f'obs/{camera}'][frame][::-1, ::-1])
                           for camera in IMAGE_KEYS]
                    pose = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                    group = f"{task}/{event['subject']}"
                    examples[group].append((episode, pose, model.grid(rgb), event['local']))
                    signature = sha_frame(np.stack(rgb), pose)
                    sources[f'{episode}/{frame}/{event["subject"]}'] = signature
        print('clean training task', task, len(seen), len(sources), flush=True)
    assert len(seen) == receipt['donors'] and len(sources) == receipt['events']
    return examples, sources, seen


def fit_examples(examples, calibration):
    groups = {}
    pool, targets, shuffled = [], [], []
    for group, examples_group in sorted(examples.items()):
        task = int(group.split('/', 1)[0])
        y = np.array([v[3] for v in examples_group])
        anchor = np.median(y, axis=0)
        points = anchor + OFFSETS
        mass = softmax(-.5 * np.square((points[None] - y[:, None]) / .01).sum(2), axis=1)
        x = np.stack([design(g, anchor, p, calibration[task]) for _, p, g, _ in examples_group])
        # Pair images with a different demonstration's target where possible.
        ep = np.array([e for e, *_ in examples_group])
        sizes = range(1, len(ep))
        shift = max(sizes, key=lambda i: int((ep != np.roll(ep, i)).sum()), default=0)
        pool.extend(x)
        targets.extend(mass)
        shuffled.extend(np.roll(mass, shift, axis=0))
        proprio = np.stack([descriptors(p) for _, p, _, _ in examples_group])
        lower = np.r_[[.005] * 3, [.02] * 6, [.002] * 2]
        scale = np.maximum(proprio.std(0), lower)
        groups[group] = dict(anchor=anchor.tolist(), prior=mass.mean(0).tolist(), labels=y.tolist(),
                             proprio=proprio.tolist(), scale=scale.tolist(), episodes=ep.tolist(),
                             shuffle_shift=shift, cross_episode_shuffled=int((ep != np.roll(ep, shift)).sum()))
    x = np.stack(pool)
    # The location prior varies with object role. Keep it unchanged by giving
    # every sample its own prior in the pooled fit.
    priors = np.concatenate([np.repeat(np.asarray(g['prior'])[None], len(g['episodes']), axis=0)
                             for g in groups.values()])
    return dict(groups=groups, dino=fit(x, np.stack(targets), priors),
                shuffled=fit(x, np.stack(shuffled), priors))


def main(bank):
    alloc = setup()
    out = HERE / f"vision_train_{alloc['JobId']}"
    out.mkdir()
    examples, sources, seen = collect(bank)
    models = fit_examples(examples, load_calibration())
    for name, obj in [('models.json', models), ('rgb_manifest.json', sources)]:
        (out / name).write_text(json.dumps(obj))
    result = dict(job=alloc['JobId'], examples=len(sources), episodes=len(seen), groups=len(groups),
                  protocol=sha(HERE / 'visual_protocol.md'), bank=sha(bank / 'verified.json'),
                  code=sha(__file__), teacher=sha(DINO / 'model.safetensors'),
                  sources={str(p): sha(p) for p in out.glob('*.json')})
    (out / 'trained.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def sha_frame(rgb, pose):
    import hashlib
    return hashlib.sha256(rgb.tobytes() + np.asarray(pose).tobytes()).hexdigest()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
