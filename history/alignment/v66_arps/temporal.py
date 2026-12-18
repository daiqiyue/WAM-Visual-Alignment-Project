"""Teacher-only dataset-frame horizons; no change to native Cosmos latent positions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetTimeline:
    # Dataset frames, not seconds or simulator steps after no-op removal.
    groups: tuple = ((2, 4, 6, 8), (10, 12, 14, 16))
    history: tuple = (-12, -8, -4, 0)

    def causal_clip(self, endpoint, episode_length):
        assert 0 <= endpoint < episode_length
        indices = tuple(max(0, endpoint + offset) for offset in self.history)
        assert max(indices) == endpoint and all(i <= endpoint for i in indices)
        return indices

    def targets(self, current, episode_length):
        assert 0 <= current < episode_length
        result = []
        for offsets in self.groups:
            # A group is used only when the complete fixed horizon is available.
            valid = all(current + offset < episode_length for offset in offsets)
            endpoints = tuple(current + offset for offset in offsets) if valid else ()
            result.append(dict(offsets=offsets, valid=valid, endpoints=endpoints,
                clips=tuple(self.causal_clip(u, episode_length) for u in endpoints)))
        return dict(current_clip=self.causal_clip(current, episode_length), horizons=result)
