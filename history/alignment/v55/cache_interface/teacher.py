"""Read existing clean Theia targets; never encode or write feature files."""
from collections import OrderedDict
import hashlib
import json
import time
import torch
from v6.teachers import arrange_patches, identity_hash
from v33.common import ROOT


class ReadOnlyTheiaTeacher:
    def __init__(self, kind='control', check_reference=True, device='cuda'):
        assert kind == 'control'
        self.kind, self.device = kind, device
        self.reference_root = ROOT / 'alignment/v6/cache/theia/c91c89f743135cbc'
        self.identity = json.loads((self.reference_root / 'identity.json').read_text())
        assert identity_hash(self.identity)[:16] == self.reference_root.name
        assert self.identity['kind'] == 'theia' and self.identity['grid'] == 'native14'
        assert self.identity['output'] == 'encoder_patch768_no_CLS'
        assert self.identity['dataset_split'] == json.loads((ROOT / 'dataset_split_v3.json').read_text())['identity_sha256']
        self.model = None  # No live teacher weights or encoder are needed.
        self.features = OrderedDict()
        self.hits = self.misses = self.validated = 0
        self.read_seconds = 0.

    @torch.no_grad()
    def targets(self, window, data):
        assert window['split'] == data.split and data.split in ['train', 'validation']
        assert window['episode_index'] in {episode['episode_index'] for episode in data.episodes}
        _, frames = data.episode(window['episode_index'])
        values = []
        for offset in [0, 2]:
            for view, camera in enumerate(['image', 'wrist_image']):
                frame = min(window['current_index'] + offset, len(frames[camera]) - 1)
                rgb_hash = hashlib.sha256(frames[camera][frame].tobytes()).hexdigest()
                key = (data.split, rgb_hash)
                if key in self.features:
                    self.hits += 1
                    feature = self.features[key]
                else:
                    started = time.perf_counter()
                    path = self.reference_root / f"{data.split}_e{window['episode_index']}_f{frame}_v{view}.pt"
                    # Missing/invalid targets fail explicitly; no implicit encode,
                    # teacher substitution, dtype change or cache-file creation.
                    payload = torch.load(path, map_location='cpu', weights_only=False)
                    assert payload['rgb_sha256'] == rgb_hash, path
                    assert payload['teacher_identity'] == identity_hash(self.identity), path
                    feature = payload['feature']
                    assert feature.shape == (14, 14, 768) and feature.dtype == torch.bfloat16
                    assert torch.isfinite(feature).all()
                    self.features[key] = feature
                    self.misses += 1
                    self.validated += 1
                    self.read_seconds += time.perf_counter() - started
                self.features.move_to_end(key)
                while len(self.features) > 64:
                    self.features.popitem(last=False)
                values.append(feature)
        return arrange_patches(torch.stack(values).reshape(2, 2, 14, 14, 768)).to(self.device).float()

    def cost(self):
        return dict(actual_encoded_images=0, encoding_seconds=0., feature_disk_writes=0,
                    RAM_cache_entries=len(self.features), RAM_cache_max_entries=64,
                    hits=self.hits, misses=self.misses, reference_BF16_exact_images=0,
                    cached_payload_RGB_identity_shape_dtype_validations=self.validated,
                    cache_read_seconds=self.read_seconds, no_live_teacher_model=True,
                    no_OOD_data_paths=True, teacher_used_only_for_loss=True,
                    scope='Existing targets read and verified; no new encoder-equality comparison claimed')
