"""Validation-only native loader, inheriting the unchanged v14 item assembly."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from v14.data import Windows as OriginalWindows
from v3.common import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def read(path):
    return json.loads(Path(path).read_text())


class Windows(OriginalWindows):
    def __init__(self, split='validation'):
        assert split == 'validation', 'Held-out data cannot enter the training loader'
        self.split = split
        proof = read(HERE / 'full_render_admission.json')
        assert proof['passed'] and proof['cached_episodes'] == 71 and proof['window_count'] == 142
        self.plan = read(HERE / 'windows.json')
        self.cache = {r['episode_index']: r for r in proof['rows']}
        self.windows = {w['key']: w for w in self.plan['windows']}
        self.sequence = [w['key'] for w in self.plan['windows']]
        manifest = read(ROOT / 'dataset_split_v3.json')
        self.episodes = sorted([e for e in manifest['episodes'] if e['split'] == split and e['length'] >= 9],
                               key=lambda e: (e['task_index'], e['episode_index']))
        self.groups = {t: sorted([e for e in self.episodes if e['task_index'] == t],
                                key=lambda e: digest(['v3_episode_order', e['episode_index']])) for t in range(10)}
        qualification = read(HERE / 'qualification.json')
        path = Path(qualification['arrays_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == qualification['arrays_sha256']
        with np.load(path) as values:
            self.labels = {str(k): {n: values[n][i].copy() for n in ['actions', 'action_mask', 'future_valid']}
                           for i, k in enumerate(values['keys'])}
        assert len(self.episodes) == len(self.cache) == 71 and len(self.windows) == len(self.labels) == 142
        self.coverage, self.episodes_used = set(), set()

    def coverage_report(self):
        result = super().coverage_report()
        result.update(evaluated_fixed_validation_episode_subset=71,
                      evaluated_fixed_validation_windows=142, validation_scope='separate extended validation71')
        return result


class OpticalCache:
    def __init__(self):
        self.proof = read(HERE / 'optical_cache_admission.json')
        assert self.proof['passed'] and self.proof['windows'] == 142
        path = Path(self.proof['RGB_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == self.proof['RGB_sha256']
        with np.load(path) as values:
            self.RGB = values['RGB'].copy()
        self.records = {r['sample']: r for r in self.proof['rows']}
        assert self.RGB.shape == (142, 2, 256, 256, 3) and self.RGB.dtype == np.uint8

    def get(self, item, index=None, validation=False):
        assert validation and index is None
        current = item['current']
        row = self.records[item['key']]
        clean = np.stack([current.image, current.wrist_image])
        assert hashlib.sha256(clean.tobytes()).hexdigest() == row['clean_current_sha256']
        assert hashlib.sha256(current.proprio.tobytes()).hexdigest() == row['proprio_sha256']
        assert current.instruction == row['instruction']
        assert row['augmentation_seed'] == 1900000 + row['validation_index']
        images = self.RGB[row['cache_array_index']]
        assert hashlib.sha256(images.tobytes()).hexdigest() == row['RGB_sha256']
        assert np.array_equal(images[1], current.wrist_image)
        return replace(current, image=images[0].copy(), wrist_image=images[1].copy()), row['augmentation'].copy()


@lru_cache(maxsize=1)
def augmented_cache():
    return OpticalCache()
