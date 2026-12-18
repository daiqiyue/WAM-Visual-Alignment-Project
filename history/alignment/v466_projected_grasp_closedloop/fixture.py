"""Exercise the exact hook entry point without model weights or a GPU."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write

from . import evaluate


def run():
    evaluate.probe.reader.fixture()
    field = evaluate.probe.cue.CleanExternalCue()
    obs = SimpleNamespace(instruction=next(iter(field.priors)))
    runtime = object()
    calls, offsets = [], []
    expected = np.ones((8, 7), dtype=np.float32)
    seed = 582

    @contextmanager
    def hook(model, weight):
        assert model is runtime and weight.device.type == 'cpu' and weight.shape == (196,)
        offsets.append(weight.numpy().copy().reshape(14, 14))
        yield list(range(32)) if weight.any() else []

    def predict(current, actual_seed):
        assert current is obs and actual_seed == seed
        calls.append(actual_seed)
        return expected

    state = torch.random.get_rng_state()
    with patch.object(evaluate.probe.reader, 'applied', hook):
        for arm in evaluate.ARMS:
            cmds, cells = evaluate.action(runtime, field, obs, seed, predict, arm, 'cpu')
            assert cmds is expected and cells == np.count_nonzero(offsets[-1])
    assert calls == [seed, seed] and torch.equal(state, torch.random.get_rng_state())
    assert np.count_nonzero(offsets[0]) > 0 and not np.array_equal(*offsets)
    np.testing.assert_array_equal(offsets[1], np.roll(offsets[0], (7, 7), axis=(0, 1)))
    out = evaluate.ROOT / 'fixture.json'
    assert not out.exists()
    write(out, dict(evaluator_sha256=sha(evaluate.__file__), real_reader_fixture=True,
                    render_and_model_not_loaded=True, prediction_calls_per_arm=1, shifted_cells_preserved=True,
                    seed_unchanged=True, rng_unchanged=True))
    print('PROJECTED_GRASP_DIRECT_CPU_FIXTURE_PASSED', flush=True)


if __name__ == '__main__':
    run()
