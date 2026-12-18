"""Use retrieved visual information only for the policy's gripper lane."""

from unittest.mock import patch

import numpy as np


def replace_gripper(native, candidate):
    """Retain the original six physical pose commands, including float32 rounding."""
    assert native.shape == candidate.shape == (8,7)
    assert native.dtype == candidate.dtype and np.isfinite(native).all() and np.isfinite(candidate).all()
    assert np.isin(native[:,6], (0.,1.)).all() and np.isin(candidate[:,6], (0.,1.)).all()
    result = native.copy()
    result[:,6] = candidate[:,6]
    assert result[:,:6].tobytes() == native[:,:6].tobytes()
    return result


class PatchGripper:
    def __init__(self, runtime, roster, instruction_tasks, threshold, expected_bank, shifted):
        import torch
        from v440_clean_patch_memory_retrieval import probe

        self.runtime = runtime
        self.probe = probe
        self.instructions = instruction_tasks
        self.threshold = threshold
        self.shifted = shifted
        self.encode = probe.retrieval.encoder(probe.spatial.DINO3)
        slots = probe.slots.INDICES
        indices = np.concatenate((slots['current_external'],slots['current_wrist']))
        assert np.array_equal(np.sort(indices),np.arange(392))
        self.positions = torch.as_tensor(indices,device='cuda')
        with torch.no_grad():
            self.bank, actual = probe.reference_bank(runtime,self.encode,roster,self.positions)
        assert actual == expected_bank
        self.decision = None

    def commands(self, observation, seed, native_predict, first):
        import torch

        task = self.instructions[observation.instruction]
        refs, values = self.bank[task]
        cpu, gpu = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        query = None
        if first:
            query = self.encode(observation)
            _, scores = self.probe.retrieval.select(query,refs)
            similarity = float(scores.median())
            self.decision = dict(instruction=observation.instruction, task=task, similarity=similarity,
                                 active=similarity < self.threshold)
        assert self.decision is not None and self.decision['instruction'] == observation.instruction
        with patch.object(self.runtime, 'predict_action', native_predict), torch.no_grad():
            if self.decision['active']:
                if query is None:
                    query = self.encode(observation)
                regional = self.probe.slots.regional
                memory = regional.memory(self.runtime,observation,seed)
                picked, _ = self.probe.retrieval.select(query,refs,shifted=self.shifted)
                edited = self.probe.retrieval.mix(memory,values,picked,self.positions)
                assert all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(memory,edited,strict=True))
                native = regional.action(self.runtime,observation,seed,memory)
                candidate = regional.action(self.runtime,observation,seed,edited)
                result = replace_gripper(native,candidate)
            else:
                native = candidate = result = native_predict(observation,seed)
        assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
        return result, dict(decision=self.decision.copy(), candidate_gripper=candidate[:,6].tolist(),
                            native_gripper=native[:,6].tolist())
