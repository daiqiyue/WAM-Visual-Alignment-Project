"""CPU fixture for transparent sampling-time hooks and cached-observation timing."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import json
import sys
import numpy as np
import mujoco
from .sensor_probe import KEYS, SensorTimeProbe
from .full_data import snapshot, exact_snapshot


@contextmanager
def preserve_numpy():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def fixture():
    xml = '<mujoco><worldbody><body name="ball"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    models = [mujoco.MjModel.from_xml_string(xml) for _ in range(2)]
    data = [mujoco.MjData(m) for m in models]
    for m, d in zip(models, data):
        mujoco.mj_forward(m, d)
    returned = {}
    context_calls = []

    def environment(index):
        d = data[index]
        sensors = {}
        for k, key in enumerate(KEYS):
            def sensor(cache, key=key, k=k):
                # Destination consumes randomness deliberately; context must restore it.
                if index == 1:
                    np.random.random()
                value = np.array([d.qpos[0], k], dtype=np.float64)
                if index == 0:
                    returned[key] = value
                return value
            sensor.__modality__ = 'image' if 'image' in key else 'proprio'
            sensors[key] = NS(_sensor=sensor)
        return NS(env=NS(_observables=sensors),
                  sim=NS(_render_context_offscreen=NS(gl_ctx=NS(make_current=lambda:context_calls.append(index))),
                         model=NS(_model=models[index]), data=NS(_data=d,
                          cam_xpos=d.cam_xpos, cam_xmat=d.cam_xmat)))

    src, dst = environment(0), environment(1)
    probe = SensorTimeProbe(src, dst, preserve_numpy)
    originals = {k: src.env._observables[k]._sensor for k in KEYS}
    probe.install()
    assert all(src.env._observables[k]._sensor.__modality__ == originals[k].__modality__ for k in KEYS)
    probe.active = 64
    data[0].qpos[0] = .25
    data[0].time = 1.0
    mujoco.mj_forward(models[0], data[0])
    before = snapshot(data[0])
    np.random.seed(7)
    rng = np.random.get_state()
    values = {k: src.env._observables[k]._sensor({}) for k in KEYS}
    assert all(values[k] is returned[k] for k in KEYS)
    assert exact_snapshot(data[0], before)
    now = np.random.get_state()
    assert rng[0] == now[0] and np.array_equal(rng[1], now[1]) and rng[2:] == now[2:]
    # Advance only the fixture's state: stored observation remains from sample time.
    data[0].qpos[0] = .75
    data[0].time = 1.05
    canonical = probe.capture(64, values)
    assert all(np.array_equal(canonical[k], values[k]) for k in KEYS)
    assert values[KEYS[0]][0] != data[0].qpos[0]
    probe.active = None
    for key in KEYS:
        src.env._observables[key]._sensor({})
    assert len(probe.checks) == 5
    assert context_calls == [0,1,0,1,0], context_calls
    probe.close()
    assert all(src.env._observables[k]._sensor is originals[k] for k in KEYS)
    return dict(passed=True, sampled_returns_preserve_identity=True, source_data_unchanged=True,
                RNG_exact=True, sensor_modality_metadata_preserved=True, render_contexts_explicitly_restored=True, canonical_matches_cached_sample=True,
                end_state_is_not_cached_sample_demonstrated=True,
                inactive_hook_does_not_probe=True, all_hooks_restored=True,
                official_CPU_MuJoCo_version=mujoco.__version__, GPU_compute=0)


if __name__ == '__main__':
    value = fixture()
    with open(sys.argv[1], 'x') as f:
        json.dump(value, f, indent=2)
    print(value)
