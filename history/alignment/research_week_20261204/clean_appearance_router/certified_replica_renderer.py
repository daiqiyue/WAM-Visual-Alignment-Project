"""Select the bit-exact glass implementation for future replica panels only."""

from pathlib import Path
from unittest.mock import patch

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from v125_plus_glass_replay.exact_glass import build_fast
from v125_plus_glass_replay.production_renderer import CONTRACT, checked
from v125_plus_glass_replay.verify_cpu import VENDOR
from . import expanded_panel as runner


HERE = Path(__file__).resolve().parent
CERTIFICATE = HERE / 'replica_renderer_certificate.json'
BASE_PROOF = HERE / 'expanded_glass_cpu_parity.json'
REPLAYS = {44: HERE / 'glass_rollout_replay_7584948/44/verified.json',
           45: HERE / 'glass_rollout_replay_7584819/verified.json',
           47: HERE / 'glass_rollout_replay_7584948/47/verified.json'}


def freeze():
    assert not CERTIFICATE.exists()
    legacy = checked(CONTRACT)
    assert 1 in legacy['severities']
    base = panel.read(BASE_PROOF)
    assert base['vendor_sha256'] == panel.sha(VENDOR)
    library = Path(base['library'])
    assert panel.sha(library) == base['library_sha256'] == panel.sha(Path(legacy['library']))
    sources = {str(p): panel.sha(p) for p in (Path(__file__), CONTRACT, BASE_PROOF, library, VENDOR)}
    execution = panel.sha(runner.EXECUTION)
    for code, proof in REPLAYS.items():
        row = panel.read(proof)
        assert row['execution'] == execution and row['code'] == code
        assert row['approved_actions_and_terminal_identical'] and row['new_scored_rollouts'] == 0
        archived = Path(row['archived'])
        expected = panel.read(archived)
        assert expected['execution'] == execution and expected['case'] == row['case'] and expected['arm'] == 'native'
        sources[str(proof)] = panel.sha(proof)
        sources[str(archived)] = panel.sha(archived)
        for name in ('actions.npy', 'action_trace.jsonl', 'first_actor_input.json', 'initial_sim_state.npy'):
            actual = proof.with_name(name)
            digest = expected['assets'][name]
            assert panel.sha(actual) == panel.sha(archived.with_name(name)) == digest
            sources[str(actual)] = digest
        meta = panel.read(proof.with_name('metadata.json'))
        assert (meta['steps'], meta['success'], meta['termination_reason']) == (expected['steps'], expected['success'], expected['reason'])
    assert not list((HERE / 'replica_evaluation').glob('order_*/expanded_run_*'))
    panel.write(CERTIFICATE, dict(library=str(library), glass_codes=[41, *sorted(REPLAYS)], sources=sources,
        purpose='Use the verified bit-exact renderer on replica evaluations. The primary official panel keeps its frozen native renderer.'))
    print('Replica renderer certified', panel.sha(CERTIFICATE), flush=True)


def load(certificate, digest):
    assert panel.sha(certificate) == digest
    record = panel.read(certificate)
    assert all(panel.sha(Path(path)) == expected for path, expected in record['sources'].items())
    return record


def worker(pipe, directory, mode, *, certificate, digest):
    record = load(Path(certificate), digest)
    original_bind = runner.bind_renderer
    codes = set(record['glass_codes'])

    def bind(folder):
        binding, factory = original_bind(folder)
        from libero.libero.envs import env_wrapper

        assert Path(env_wrapper.__file__).resolve() == VENDOR.resolve()
        native = env_wrapper.glass_blur
        batch = build_fast(record['library'], native)

        def glass(image, severity=1):
            return (batch if 40 + severity in codes else native)(image, severity)

        env_wrapper.glass_blur = glass
        panel.write(folder / 'glass_certificate.json', dict(sha256=digest, glass_codes=sorted(codes)))
        return binding, factory

    with patch.object(runner, 'bind_renderer', bind):
        runner.render_worker(pipe, directory, mode)


if __name__ == '__main__':
    freeze()
