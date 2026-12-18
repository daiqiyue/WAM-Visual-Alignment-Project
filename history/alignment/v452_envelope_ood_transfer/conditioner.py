"""Frozen conditioning built from observable state and the original clean training index."""

from functools import lru_cache

import numpy as np
import torch

from v449_state_matched_visual_retrieval import qualify as original
from v451_clean_memory_envelope import geometry


class Conditioner:
    def __init__(self, runtime, plan):
        from v6.data import Windows

        self.runtime = runtime
        self.plan = plan
        self.train = Windows('train')
        self.slots = original.prior.slots
        indices = np.concatenate((self.slots.INDICES['current_external'], self.slots.INDICES['current_wrist']))
        assert np.array_equal(np.sort(indices), np.arange(392))
        self.positions = torch.as_tensor(indices, device='cuda')
        self.eligible = {t: [r for r in plan['index'] if r['task'] == t] for t in range(10)}
        self.scales = {t: np.asarray(plan['scales'][str(t)]) for t in range(10)}
        self.instruction_tasks = {r['instruction']: r['task_index'] for r in self.train.episodes}
        assert len(self.instruction_tasks) == 10
        self.cached_reference = lru_cache(maxsize=24)(self._reference)

    @torch.no_grad()
    def _reference(self, episode, frame, task):
        obs, _ = original.images(self.train, dict(episode=episode, frame=frame, task=task, split='train'))
        self.train.episode.cache_clear()
        return torch.stack([r[0, self.positions] for r in self.slots.regional.memory(self.runtime, obs, self.plan['seed'])])

    @torch.no_grad()
    def memories(self, current, seed):
        task = self.instruction_tasks[current.instruction]
        options = self.eligible[task]
        position = original.support.descriptor(current.proprio)
        selected, distances = original.support.nearest(position, options, self.scales[task], self.plan['neighbors'])
        examples = [options[i] for i in selected]
        before_cpu, before_gpu = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        native = self.slots.regional.memory(self.runtime, current, seed)
        bank = torch.stack([self.cached_reference(r['episode'], r['frame'], task) for r in examples], dim=1)
        envelope, radial, active = [], [], []
        squared, squared_center, modified, modified_center = [], [], [], []
        for source, refs in zip(native, bank, strict=True):
            one, other, mask = geometry.edit(source, refs, self.positions)
            envelope.append(one)
            radial.append(other)
            active.append(int(mask.sum()))
            x = source[0, self.positions].float()
            a, b = one[0, self.positions].float(), other[0, self.positions].float()
            squared.append(float((a-x).square().mean()))
            squared_center.append(float((b-x).square().mean()))
            modified.append(int((a != x).sum()))
            modified_center.append(int((b != x).sum()))
        assert torch.equal(before_cpu, torch.random.get_rng_state()) and torch.equal(before_gpu, torch.cuda.get_rng_state())
        diagnostics = dict(reference_task=task, donor_episodes=[r['episode'] for r in examples], closest=float(distances[selected[0]]),
                           activated=active, edited_elements=modified, center_edited_elements=modified_center,
                           envelope_rms=float(np.sqrt(np.mean(squared))), center_rms=float(np.sqrt(np.mean(squared_center))))
        return dict(native=native, envelope=envelope, equal_norm_center=radial), diagnostics
