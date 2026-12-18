"""Replay one existing native closed loop to audit the batched glass renderer."""

from argparse import ArgumentParser
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from v125_plus_glass_replay.exact_glass import build_fast
from v125_plus_glass_replay.verify_cpu import VENDOR
from . import expanded_panel
from .expanded_glass_transport import CERTIFICATE
from .expanded_transport import TransportPolicy


CASES = {44: 'plus_long_1703_i09', 45: 'plus_long_1560_i10', 47: 'plus_long_1835_i10'}
PULSE = expanded_panel.HERE / 'expanded_glass_transport_7584695/verified.json'


def process_main(pipe, directory, mode, library, code):
    bind_native = expanded_panel.bind_renderer

    def bind_verified(folder):
        binding, factory = bind_native(folder)
        from libero.libero.envs import env_wrapper

        assert Path(env_wrapper.__file__).resolve() == VENDOR.resolve()
        official = env_wrapper.glass_blur
        replay = build_fast(library, official)

        def glass(image, severity=1):
            method = replay if 40 + severity == code else official
            return method(image, severity)

        env_wrapper.glass_blur = glass
        return binding, factory

    with patch.object(expanded_panel, 'bind_renderer', bind_verified):
        expanded_panel.render_worker(pipe, directory, mode)


def replay_case(place, case, witness, existing, code, prior, features, out, identity):
    out.mkdir()
    policy = TransportPolicy(features, {}, {}, {}, {})
    policy.case, policy.arm_under_test = case, 'native'
    policy.dest = out
    policy.expected_start = dict(observation={k: existing['first'][k] for k in expanded_panel.OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    ctx = mp.get_context('spawn')
    pipe, child = ctx.Pipe()
    process = ctx.Process(target=process_main, args=(child, out / 'renderer', features.rt.mode, prior['library'], code))
    process.start()
    child.close()
    try:
        pipe.send(('qualify', case, witness))
        assert pipe.poll(180)
        signal, details = pipe.recv()
        assert signal == 'qualified', details
        assert details['first'] == details['second'] == existing['first'], 'Replay start differs from archived official start'
        panel.write(out / 'qualified_start.json', details)
        result = expanded_panel.old.run_trial(policy, process, pipe, dict(case=case, first=existing['first']), out)
        for field, expected in (('steps', 'steps'), ('success', 'success'), ('termination_reason', 'reason')):
            assert result[field] == existing[expected]
        for name in ('actions.npy', 'action_trace.jsonl', 'first_actor_input.json', 'initial_sim_state.npy'):
            assert panel.sha(out / name) == existing['assets'][name], name
        assert result['reset_and_all_chunk_seeds_verified']
    finally:
        if process.is_alive():
            try:
                pipe.send(('stop',))
            except OSError:
                pass
        pipe.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)
    original = panel.read(Path(existing['receipt']).with_name('metadata.json'))
    evidence = dict(execution=identity, allocation=place, case=case['case_id'], code=code,
        archived=existing['receipt'], approved_actions_and_terminal_identical=True, original_seconds=original['seconds'],
        original_node=existing['node'], replay_node=place['NodeList'], batched_seconds=result['seconds'],
        steps=result['steps'], new_diagnostic_rollouts=1, new_scored_rollouts=0)
    panel.write(out / 'verified.json', evidence)
    print('glass full replay parity', code, original['seconds'], result['seconds'], flush=True)


@torch.no_grad()
def main(codes):
    place = expanded_panel.old.live_allocation()
    _, plan, cases, witnesses = expanded_panel.locked_inputs()
    identity, _ = expanded_panel.checked_execution(cases)
    prior, pulse = panel.read(CERTIFICATE), panel.read(PULSE)
    assert pulse['cpu_parity'] == panel.sha(CERTIFICATE) and not pulse['trained_policy_calls']
    assert prior['library_sha256'] == panel.sha(Path(prior['library'])) and prior['vendor_sha256'] == panel.sha(VENDOR)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    base = expanded_panel.HERE / f"glass_rollout_replay_{place['JobId']}"
    base.mkdir()
    assert len(codes) == len(set(codes))
    (base / 'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    with TemporaryDirectory() as scratch:
        features = expanded_panel.old.Extractor(Path(scratch) / 'runtime')
        assert features.point['receipt']['sha256'] == plan['checkpoint']
        for code in codes:
            cid = CASES[code]
            case = cases[cid]
            assert case['expected_noise_code'] == code
            assert any(row['case'] == cid and row['code'] == code and row['observed_transitions'] == 16 for row in pulse['rows'])
            existing = expanded_panel.checked_arms(case, identity)['native']
            replay_case(place, case, witnesses[cid], existing, code, prior, features, base / str(code), identity)
        features.verify()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('code', nargs='+', type=int, choices=sorted(CASES))
    main(parser.parse_args().code)
