"""Observe native sensor sampling; never force source observations or step a renderer."""
from functools import wraps
import numpy as np
from .full_data import copy_full_data, snapshot, exact_snapshot

KEYS = ['robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos',
        'agentview_image', 'robot0_eye_in_hand_image']


class SensorTimeProbe:
    def __init__(self, source, canonical, rng_context):
        self.source, self.canonical, self.rng_context = source, canonical, rng_context
        self.active = None
        self.buffers = {}
        self.checks = []
        self.originals = {}
        self.installed = False

    def install(self):
        assert not self.installed
        src = self.source.env._observables
        dst = self.canonical.env._observables
        for key in KEYS:
            original = src[key]._sensor
            self.originals[key] = original

            @wraps(original)
            def observed(cache, key=key, original=original):
                value = original(cache)
                if self.active is not None:
                    data = self.source.sim.data._data
                    before = snapshot(data)
                    with self.rng_context():
                        proof = copy_full_data(self.source.sim.model._model, data,
                                               self.canonical.sim.data._data)
                        # Native counterpart sensor, evaluated at the identical sampling instant.
                        image_sensor = 'image' in key
                        if image_sensor:
                            self.canonical.sim._render_context_offscreen.gl_ctx.make_current()
                        try:
                            counterpart = dst[key]._sensor(dict(cache))
                        finally:
                            if image_sensor:
                                self.source.sim._render_context_offscreen.gl_ctx.make_current()
                    assert exact_snapshot(data, before)
                    if key not in ['agentview_image', 'robot0_eye_in_hand_image']:
                        assert np.array_equal(value, counterpart), key
                    if 'image' in key:
                        assert np.array_equal(self.source.sim.data.cam_xpos,
                                              self.canonical.sim.data.cam_xpos)
                        assert np.array_equal(self.source.sim.data.cam_xmat,
                                              self.canonical.sim.data.cam_xmat)
                    self.buffers.setdefault(self.active, {})[key] = dict(
                        source=np.array(value, copy=True), canonical=np.array(counterpart, copy=True),
                        source_time=float(data.time))
                    self.checks.append(dict(preaction=self.active, key=key,
                                            source_all_checked_data_unchanged=True, **proof))
                return value

            src[key]._sensor = observed
        self.source.sim._render_context_offscreen.gl_ctx.make_current()
        self.installed = True

    def capture(self, step, native_observation):
        rows = self.buffers[step]
        assert set(rows) == set(KEYS)
        for key in KEYS:
            # Background perturbations must not add post-sensor processing.
            assert np.array_equal(rows[key]['source'], native_observation[key]), key
        return {key: row['canonical'].copy() for key, row in rows.items()}

    def close(self):
        if self.installed:
            for key, original in self.originals.items():
                self.source.env._observables[key]._sensor = original
            self.installed = False
