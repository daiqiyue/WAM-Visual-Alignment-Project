"""Relative MSE on the eight memories actually passed to action attention."""
import torch

def memory_consistency(predicted, clean_target):
    assert len(predicted)==len(clean_target)==8
    terms=[]
    for student,target in zip(predicted,clean_target):
        assert student.shape==target.shape==(1,784,2048)
        target=target.detach().float()
        scale=target.square().mean(-1).clamp_min(1e-6)
        terms.append(((student.float()-target).square().mean(-1)/scale).mean())
    return torch.stack(terms).mean()
