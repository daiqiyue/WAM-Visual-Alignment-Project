"""Pair frozen online instruction resolution with the unmodified v184 controller."""

from argparse import ArgumentParser
from pathlib import Path
import random
import time

import numpy as np
import torch

from expanded_plus.protocol import checked as checked_official
from v3.evaluate import Policy, run_trial
from wrappers.models import CurrentObservation
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import expanded_panel as renderer
from research_week_20261204.local_grasp_likelihood.run import Extractor, live_allocation

from .probe import HERE, LOCK, OFFICIAL, READY, Resolver, asset_digest


PLAN = HERE / 'closedloop_execution.json'
ARMS = ('native_clean', 'raw_language', 'resolved_language')
PAIR_FIELDS = ('image_sha256', 'wrist_sha256', 'proprio_sha256', 'post_warmup_simulator_state_sha256',
               'goal_before_policy', 'robot', 'noise_code', 'camera_settings')


def freeze():
    official = checked_official()
    readiness = read(READY)
    assert readiness['protocol_sha256'] == official['identity_sha256']
    declaration = read(HERE.parent / 'independent_registration/execution.json')
    checkpoint = declaration['checkpoints']['0']['digest']
    cases = sorted(official['cases'], key=lambda c: (c['task_index'], c['init_state_id'], c['case_id']))
    anchors = {(c['task_index'], c['init_state_id']): c for c in cases if c['category'] == 'Clean'}
    pairs = {}
    for case in (c for c in cases if c['category'] == 'Language Instructions'):
        anchor = anchors[case['task_index'], case['init_state_id']]
        assert case['raw_float64_sha256'] == anchor['raw_float64_sha256']
        a, b = (readiness['rows'][x['case_id']] for x in (anchor, case))
        assert all(row['status'] == 'passed' and row['repeated_exact'] for row in (a, b))
        clean, altered = a['first'], b['first']
        assert all(clean[key] == altered[key] for key in PAIR_FIELDS)
        assert clean['instruction'] in read(LOCK)['canonical'] and clean['instruction'] != altered['instruction']
        assert all(x['seed'] == 7 for x in (anchor, case))
        pairs[case['case_id']] = [anchor, case]
    assert len(pairs) == len(anchors) == 20
    sources = (Path(__file__), HERE / 'closedloop.md', HERE / 'CLOSEDLOOP.sbatch', OFFICIAL, READY,
               LOCK, HERE / 'probe.py', Path(renderer.__file__))
    write(PLAN, dict(sources={str(p): sha(p) for p in sources}, pairs=pairs, pilot=next(iter(pairs)),
                     checkpoint=checkpoint, arms=list(ARMS), plus_training_inputs=0))


class LiveInstructionPolicy(Policy):
    def __init__(self, runtime, resolver):
        super().__init__(runtime)
        self.resolver = resolver

    def reset(self):
        self.effective = None
        random.seed(7)
        return super().reset()

    def action(self, current, seed):
        assert current.instruction == self.first['instruction']
        if self.calls == 0:
            observed = {key: renderer.old.array_hash(value) for key, value in
                        zip(renderer.OBSERVATION[:-1], (current.image, current.wrist_image, current.proprio), strict=True)}
            assert all(self.first[key] == digest for key, digest in observed.items())
            started = time.monotonic()
            result = self.resolver.resolve(current.instruction) if self.use_resolver else {'prediction': None}
            resolved = result['prediction']
            self.effective = current.instruction if resolved is None else self.resolver.clean[resolved]
            write(self.destination / 'instruction.json', dict(observed=current.instruction, effective=self.effective,
                  resolution=result, used_resolver=self.use_resolver, seconds=time.monotonic() - started))
        assert self.effective is not None
        return super().action(CurrentObservation(current.image, current.wrist_image, current.proprio, self.effective), seed)


def qualification(case, witness, pipe):
    pipe.send(('qualify', case, witness))
    assert pipe.poll(180), case['case_id']
    signal, proof = pipe.recv()
    assert signal == 'qualified', proof
    assert proof['first'] == proof['second']
    return proof['first']


def arm_run(arm, case, first, base, policy, process, pipe):
    dest = base / arm
    dest.mkdir(parents=True)
    policy.first, policy.use_resolver, policy.destination = first, arm == 'resolved_language', dest
    finished = run_trial(policy, process, pipe, dict(case=case, first=first), dest)
    assert finished['status'] == 'completed' and finished['reset_and_all_chunk_seeds_verified']
    assert type(finished['success']) is bool and 1 <= finished['steps'] <= 520
    guard = read(dest / 'canonical_start_guard.json')
    assert guard['passed'] and guard['actual'] == first
    actions = np.load(dest / 'actions.npy', allow_pickle=False)
    assert actions.shape == (finished['steps'], 7) and np.isfinite(actions).all()
    assert renderer.old.array_hash(np.load(dest / 'initial_sim_state.npy', allow_pickle=False)) == first['post_warmup_simulator_state_sha256']
    first_packet = renderer.packet_trace(dest / 'action_trace.jsonl', finished['steps'])
    assets = {name: sha(dest / name) for name in ('actions.npy', 'action_trace.jsonl', 'instruction.json', 'metadata.json',
                                                  'canonical_start_guard.json', 'raw_initial_state_guard.json',
                                                  'initial_sim_state.npy', 'reset.json')}
    record = dict(finished, arm=arm, first_packet=first_packet, instruction=read(dest / 'instruction.json'), assets=assets)
    write(dest / 'verified.json', record)
    return record


@torch.no_grad()
def run(mode):
    plan = read(PLAN)
    assert all(sha(Path(path)) == value for path, value in plan['sources'].items())
    assert plan['plus_training_inputs'] == 0
    compatibility = read(HERE / 'authored_checks.json')
    assert compatibility['passed'] and compatibility['official_prompts_opened'] == 0 and compatibility['lock'] == sha(LOCK)
    recipe = read(LOCK)
    assert all(asset_digest(Path(path)) == value for path, value in recipe['weights'].items())
    assert all(asset_digest(Path(path)) == value for path, value in recipe['sources'].items())
    allocation = live_allocation()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(8)
    assert 'H100' in torch.cuda.get_device_name().upper()
    witness = read(READY)['rows']
    output = HERE / f"closedloop_GPU_{allocation['JobId']}"
    output.mkdir()
    if mode == 'full':
        pilot = read(HERE / 'deployment_pilot.json')
        assert pilot['passed'] and pilot['plan'] == sha(PLAN)
    rows = {}
    native = Extractor(output / 'runtime')
    assert native.point['receipt']['sha256'] == plan['checkpoint']
    policy = LiveInstructionPolicy(native.rt, Resolver(recipe['canonical']))
    with renderer.renderer(output / 'renderer', native.rt.mode) as (process, pipe):
        for cid, (clean, language) in plan['pairs'].items():
            if (cid == plan['pilot']) != (mode == 'pilot'):
                continue
            a, b = (qualification(case, witness[case['case_id']]['first'], pipe) for case in (clean, language))
            assert all(a[key] == b[key] for key in PAIR_FIELDS) and a['instruction'] != b['instruction']
            rows[cid] = {}
            for arm in ARMS:
                case, first = (clean, a) if arm == 'native_clean' else (language, b)
                rows[cid][arm] = arm_run(arm, case, first, output / cid, policy, process, pipe)
                print(cid, arm, rows[cid][arm]['success'], flush=True)
            aligned, reference = rows[cid]['resolved_language'], rows[cid]['native_clean']
            if aligned['instruction']['effective'] == a['instruction']:
                assert all(aligned[key] == reference[key] for key in ('first_packet', 'steps', 'success', 'termination_reason'))
                assert all(aligned['assets'][key] == reference['assets'][key] for key in ('actions.npy', 'action_trace.jsonl'))
            write(output / cid / 'paired.json', rows[cid])
    native.verify()
    write(output / 'verified.json', dict(plan=sha(PLAN), rows=rows, new_rollouts=len(rows)*3, plus_training_inputs=0))
    if mode == 'pilot':
        c = rows[plan['pilot']]
        passed = c['resolved_language']['instruction']['effective'] == c['native_clean']['instruction']['observed']
        write(HERE / 'deployment_pilot.json', dict(passed=passed, plan=sha(PLAN), result=str(output / 'verified.json')))
        assert passed


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'pilot', 'full'))
    mode = cli.parse_args().mode
    if mode == 'freeze':
        freeze()
    else:
        run(mode)
