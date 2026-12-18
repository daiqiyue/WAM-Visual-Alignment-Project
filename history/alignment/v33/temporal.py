"""Teacher-only cross-demonstration DTW targets, separated by episode split."""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from .common import ASSETS


def dtw(cost):
    count, other_count = cost.shape
    total = np.full((count + 1, other_count + 1), np.inf)
    total[0, 0] = 0
    back = {}
    for i in range(1, count + 1):
        for j in range(1, other_count + 1):
            choices = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
            parent = min(choices, key=lambda pair: total[pair])
            total[i, j] = cost[i - 1, j - 1] + total[parent]
            back[i, j] = parent
    i, j = count, other_count
    matches = [[] for _ in range(count)]
    while i and j:
        matches[i - 1].append(j - 1)
        i, j = back[i, j]
    return np.array([float(np.mean(values)) for values in matches], dtype=np.float32)


class TemporalBank:
    def __init__(self):
        self.payload = torch.load(ASSETS / 'temporal_bank.pt', map_location='cpu', weights_only=False)
        self.episodes = self.payload['episodes']
        self.groups = self.payload['groups']

    @lru_cache(maxsize=512)
    def pair(self, split, episode):
        anchor = self.episodes[episode]
        assert anchor['split'] == split
        key = f"{split}:{anchor['task_index']}"
        group = self.groups[key]
        position = group.index(episode)
        partner_id = group[(position + 1) % len(group)]
        assert partner_id != episode
        partner = self.episodes[partner_id]
        center = self.payload['task_centers'][anchor['task_index']]
        first = F.normalize(anchor['descriptors'] - center, dim=-1)
        second = F.normalize(partner['descriptors'] - center, dim=-1)
        scale = self.payload['state_scale']
        state_cost = torch.cdist(anchor['proprio'] / scale, partner['proprio'] / scale).square() / len(scale)
        # Existing recorded proprio coordinates are standardized using train only.
        cost = (1 - first @ second.T).numpy() + 0.2 * state_cost.numpy()
        mapping = dtw(cost)
        return partner_id, second, center, mapping

    def target(self, item):
        episode = item['episode_index']
        anchor = self.episodes[episode]
        partner_id, descriptors, center, mapping = self.pair(item['split'], episode)
        index = int(np.abs(anchor['frames'].numpy() - item['current_index']).argmin())
        return dict(anchor_episode=episode, partner_episode=partner_id,
                    anchor_index=index, target_index=float(mapping[index]),
                    descriptors=descriptors, center=center)
