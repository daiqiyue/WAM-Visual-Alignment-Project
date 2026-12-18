"""Observe the unchanged sampler's return; never replace action-model inputs."""
from contextlib import contextmanager


@contextmanager
def sampled_return(actor):
    original=actor.predict_action
    captured=[]
    def observed(*args,**kwargs):
        value=original(*args,**kwargs)
        assert not value.requires_grad
        captured.append(value.detach().float().cpu().clone().numpy())
        return value
    actor.predict_action=observed
    try:yield captured
    finally:actor.predict_action=original
