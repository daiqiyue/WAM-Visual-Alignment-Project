"""Native Plus stepping with real camera parameters and physical-state guards."""
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import torch
from v3.evaluate import Proxy
from v33.evaluate import array_hash
from .common import ROOT, sha, write

def render_server(pipe, suite, root, name):
    """Record and verify the requested raw state while preserving native stepping."""
    if suite == 'clean':
        from v33.evaluate import render_server as original
        return original(pipe, suite, root, name)
    try:
        from simulator_logging import prepare_simulator_logging
        prepare_simulator_logging(Path(root))
        if suite == 'clean':
            package = ROOT / 'phase1/vendor/LIBERO'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
        else:
            package = ROOT / 'alignment/vendor/LIBERO-plus'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
        sys.path.insert(0, str(package))
        from bind_egl_cuda import bind_egl_to_current_cuda
        bind_egl_to_current_cuda(Path(root) / 'binding')
        import libero.libero.envs as environments
        original = environments.OffScreenRenderEnv
        context = {}

        class CheckedEnvironment(original):
            def __init__(self, *args, **kwargs):
                assert suite == 'plus'
                super().__init__(*args, **kwargs)
                expected = context['spec']['camera_parameters']
                observed = {key: float(getattr(self.env, key)) for key in expected}
                assert observed == expected, (observed, expected)
                assert float(self.env.init_state) == 0 and self.noise == 0
                camera_id = self.sim.model.camera_name2id('agentview')
                write(context['destination'] / 'camera_configuration_guard.json', dict(
                    passed=True, expected=expected, observed=observed,
                    agentview_position=self.sim.model.cam_pos[camera_id].tolist(),
                    agentview_quaternion=self.sim.model.cam_quat[camera_id].tolist(),
                    package=str(package), no_sensor_noise=True, official_robot_initstate=0))

            def set_init_state(self, state):
                values = np.asarray(state, dtype=np.float64)
                assert np.array_equal(values, context['expected']), 'Requested raw physical state differs'
                write(context['destination'] / 'raw_initial_state_guard.json', dict(
                    passed=True, canonical_float64_sha256=array_hash(values),
                    requested_init_state_id=context['index'], source=context['source']))
                result = super().set_init_state(state)
                self.recorded_warmup_steps = 0
                return result

            def step(self, action):
                result = super().step(action)
                if hasattr(self, 'recorded_warmup_steps'):
                    self.recorded_warmup_steps += 1
                    if self.recorded_warmup_steps == 10:
                        np.save(context['destination'] / 'initial_sim_state.npy', self.sim.get_state().flatten())
                return result

        environments.OffScreenRenderEnv = CheckedEnvironment
        torch.set_num_threads(8)
        while True:
            message = pipe.recv()
            if message[0] == 'stop':
                return
            _, spec, destination = message
            destination = Path(destination)
            assert suite == 'plus' and spec['category'] == 'Camera Viewpoints'
            context['spec'] = spec
            source = package / 'libero/libero/init_files/libero_10' / (spec['base_task_name'] + '.pruned_init')
            assert sha(source) == spec['official_init_sha256']
            states = torch.load(source, map_location='cpu', weights_only=False)
            context.update(expected=np.asarray(states[spec['init_state_id']], dtype=np.float64),
                           index=spec['init_state_id'], source=str(source), destination=destination)
            proxy = Proxy(pipe, name)
            if suite == 'clean':
                from libero.libero import benchmark
                from run_diagnostic import rollout
                benchmark_suite = benchmark.get_benchmark_dict()['libero_10']()
                task = next(benchmark_suite.get_task(i) for i in range(benchmark_suite.n_tasks)
                            if benchmark_suite.get_task(i).name == spec['base_task_name'])
                result = rollout(proxy, task.language, destination, initialization_seed=7,
                                 init_state_id=spec['init_state_id'], record_video=True)
            else:
                from evaluate_plus import run
                result = run(proxy, spec, destination, record_video=True)
            pipe.send(('result', result))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()

