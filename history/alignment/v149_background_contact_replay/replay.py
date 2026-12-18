"""Replay recorded actions through the native evaluator with read-only simulator measurements."""

import multiprocessing
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from v33.common import allocation, now, sha, write
from v3.evaluate import run_trial
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from v125_plus_glass_replay.transport_gpu import RecordedPolicy

from .plan import BASE, checked, read


def touching(contacts, left, right, subjects):
    """MuJoCo contact order is arbitrary. Return a separate two-bit code per subject."""
    return [int(any((a in target and b in left) or (b in target and a in left) for a, b in contacts))
            | (2 * int(any((a in target and b in right) or (b in target and a in right) for a, b in contacts)))
            for target in subjects]


class Trace:
    def __init__(self, env):
        domain = env.env
        model = env.sim.model
        self.goals = [list(p) for p in domain.parsed_problem['goal_state']]
        self.subject_bodies = {p[1]: getattr(domain.object_states_dict[p[1]], 'parent_name', p[1])
                               for p in self.goals if len(p) > 1}
        self.names = list(dict.fromkeys(self.subject_bodies.values()))
        objects = domain.objects_dict
        self.movable = [name in objects for name in self.names]
        all_objects = {**domain.fixtures_dict, **objects}
        assert self.goals and all(name in all_objects and name in domain.obj_body_id for name in self.names), self.subject_bodies
        self.bodies = [domain.obj_body_id[name] for name in self.names]
        self.targets = [{model.geom_name2id(geom) for geom in all_objects[name].contact_geoms} for name in self.names]
        self.finger_geoms = [{model.geom_name2id(geom) for geom in env.robots[0].gripper.important_geoms[f'{side}_finger']}
                             for side in ('left', 'right')]
        assert all(self.finger_geoms) and not (self.finger_geoms[0] & self.finger_geoms[1])
        self.samples = []

    def record(self, env, close):
        data = env.sim.data
        contacts = [(data.contact[i].geom1, data.contact[i].geom2) for i in range(data.ncon)]
        goals = [bool(env.env._eval_predicate(p)) for p in self.goals]
        xyz = data.body_xpos[self.bodies].tolist()
        self.samples.append([close, touching(contacts, *self.finger_geoms, self.targets), xyz, goals])

    def save(self, path):
        write(path, dict(subjects=self.names, movable=self.movable, goals=self.goals, samples=self.samples,
                        subject_bodies=self.subject_bodies,
                        goal_subject_contact_geom_counts=[len(g) for g in self.targets],
                        columns=['close_command', 'contact_bits_left1_right2', 'body_xyz_metres', 'goal_predicates']))


def render_server(pipe, suite, root):
    import bind_egl_cuda
    from v33.evaluate import render_server as native_renderer

    destination = None

    class TrialPipe:
        def recv(self):
            nonlocal destination
            message = pipe.recv()
            if message[0] == 'trial':
                destination = Path(message[2])
            return message

        def send(self, message):
            pipe.send(message)

        def close(self):
            pipe.close()

    original_bind = bind_egl_cuda.bind_egl_to_current_cuda

    def attach(directory):
        binding = original_bind(directory)
        import libero.libero.envs as envs
        import run_diagnostic

        # The original video is in the archive. This replay only retains numeric telemetry.
        run_diagnostic.mp4 = lambda *args, **kwargs: None
        if suite == 'plus':
            import evaluate_plus
            evaluate_plus.mp4 = run_diagnostic.mp4
        native = envs.OffScreenRenderEnv

        class MeasuredEnvironment(native):
            def set_init_state(self, state):
                result = super().set_init_state(state)
                self.trace = None
                self.measured_steps = -10
                return result

            def step(self, action):
                result = super().step(action)
                if hasattr(self, 'measured_steps'):
                    self.measured_steps += 1
                    if self.measured_steps == 0:
                        self.trace = Trace(self)
                        self.trace.record(self, None)
                    elif self.measured_steps > 0:
                        self.trace.record(self, bool(action[6] > 0))
                return result

            def close(self):
                try:
                    if getattr(self, 'trace', None) is not None:
                        self.trace.save(destination/'contact_trace.json')
                finally:
                    super().close()

        envs.OffScreenRenderEnv = MeasuredEnvironment
        return binding

    bind_egl_cuda.bind_egl_to_current_cuda = attach
    native_renderer(TrialPipe(), suite, root, 'background_contact_replay')


def replay(record, process, pipe, out):
    case = record['case']
    assert sha(record['metadata']) == record['metadata_sha256'] and sha(record['actions']) == record['actions_sha256']
    assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
    commands = np.load(record['actions'], allow_pickle=False)
    assert commands.shape == (record['steps'], 7) and np.isfinite(commands).all() and np.isin(commands[:, 6], (-1, 1)).all()
    pad = (-len(commands)) % 8
    padded = np.pad(commands, ((0, pad), (0, 0)), mode='edge')
    destination = out / case['case_id']
    destination.mkdir()
    # Keep the command and state evidence even when a canonical replay fails.
    with tempfile.TemporaryDirectory(prefix=f"researcher_replay_{case['case_id']}_") as work:
        temp = Path(work)
        actor = RecordedPolicy(padded, read(case['canonical_start_reference']), temp)
        try:
            result = run_trial(actor, process, pipe, case['spec'], temp)
            assert (result['status'], result['success'], result['steps'], result['termination_reason']) == (
                'completed', record['success'], record['steps'], record['termination'])
            assert np.array_equal(commands, np.load(temp/'actions.npy', allow_pickle=False))
            assert sha(temp/'actions.npy') == record['actions_sha256']
        finally:
            files = ('metadata.json', 'raw_initial_state_guard.json', 'first_observation.json', 'contact_trace.json', 'actions.npy')
            for name in files:
                src = temp / name
                if src.is_file():
                    (destination / name).write_bytes(src.read_bytes())
    trace = read(destination/'contact_trace.json')
    assert len(trace['samples']) == record['steps'] + 1
    assert all(trace['samples'][-1][-1]) == record['success']
    write(destination/'completed.json', dict(case=case['case_id'], steps=result['steps'], success=result['success'],
          hash_sources={name: sha(destination/name) for name in files}, exact_action_sha256=record['actions_sha256'],
          exact_start=True, exact_termination=True))
    print('CONTACT_REPLAY', case['case_id'], result['steps'], result['success'], flush=True)


def run(shard):
    info = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    assert touching([(1, 8), (8, 2), (9, 1)], {1}, {2}, [{8}, {9}, {10}]) == [3, 1, 0]
    torch.set_num_threads(8)
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    labels = p['shards'][shard]
    ctx = multiprocessing.get_context('spawn')
    for suite in ('clean', 'plus'):
        parent, child = ctx.Pipe()
        render = ctx.Process(target=render_server, args=(child, suite, str(out/suite)))
        render.start()
        child.close()
        try:
            for label in labels:
                record = p['records'][label]
                if record['case']['suite'] == suite:
                    replay(record, render, parent, out)
        finally:
            stop_renderer(render, parent)
    write(out/'completed.json', dict(utc=now(), job=job, shard=shard, node=info['NodeList'], plan=p['identity_sha256'],
          cases={label: sha(out/label/'completed.json') for label in labels}, new_scored_rollouts=0, training_updates=0))


if __name__ == '__main__':
    run(sys.argv[1])
