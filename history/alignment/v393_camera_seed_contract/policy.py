"""Build vision with the sampler's actual per-chunk seed, inside its timed path."""

import json
from unittest.mock import patch

from v33.common import write
from v365_camera_isolation import development as legacy


TIMED_POLICY = legacy.prior.locked.Policy


def complete_inference(runtime, current, chunk_seed, memory, receipt=None):
    predict = runtime.predict_action
    prepare = runtime.prepare_current
    actual_seeds = []

    def observed_prepare(observation, seed, *args, **kwargs):
        assert seed == chunk_seed
        result = prepare(observation, seed, *args, **kwargs)
        assert result['seed'] == seed
        actual_seeds.append(result['seed'])
        if receipt is not None:
            receipt(result)
        return result

    with patch.object(runtime, 'prepare_current', observed_prepare):
        features = memory(runtime, current, chunk_seed)
    assert actual_seeds == [chunk_seed]

    def observed_conditioning(observation, seed, *args, **kwargs):
        assert observation is current and seed == chunk_seed
        return None, None

    with (patch.object(runtime, 'action_conditioning_pass', observed_conditioning),
          patch.object(runtime, 'memories', return_value=features)):
        value = predict(current, chunk_seed)
    return value, actual_seeds[0]


class Policy(legacy.Policy):
    def action(self, current, seed):
        record = self.dest is not None and not getattr(self, 'ipc_preflight_active', False)
        if self.calls == 0 and record:
            target = self.dest / 'camera_recipe.json'
            assert not target.exists()
            write(target, self.recipe)

        chunk = self.calls

        def memory(runtime, observation, video_seed):
            return legacy.screen.memory(runtime, observation, video_seed, self.recipe['arm'], self.recipe['fraction'])

        observed = []

        def timed_inference(observation, chunk_seed):
            assert chunk_seed == seed + chunk
            with patch.object(self.runtime, 'predict_action', original_predict):
                output, real_seed = complete_inference(self.runtime, observation, chunk_seed, memory)
            observed.append(real_seed)
            return output

        original_predict = self.runtime.predict_action
        with patch.object(self.runtime, 'predict_action', timed_inference):
            value = TIMED_POLICY.action(self, current, seed)
        assert self.calls == chunk + 1 and observed == [seed + chunk]
        if record:
            with (self.dest / 'actual_video_noise_seed.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(chunk=chunk, actual_video_seed=observed[0])) + '\n')
        return value
