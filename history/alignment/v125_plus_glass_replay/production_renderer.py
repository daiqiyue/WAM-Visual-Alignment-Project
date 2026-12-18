"""Opt-in exact glass renderer for separately locked future Plus manifests."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from .accelerated_renderer import load_contract
from .exact_glass import build_fast
from .verify_cpu import BASE, VENDOR, read


CONTRACT = BASE / 'production_renderer_contract.json'
SEVERITY8 = BASE / 'qualified_renderer.json'
SEVERITY1 = BASE / 'SEVERITY1_7191153/completed.json'
TRANSPORT = BASE / 'TRANSPORT_7191069/completed.json'


def freeze():
    assert not CONTRACT.exists()
    eight = load_contract(SEVERITY8)
    one, transport = read(SEVERITY1), read(TRANSPORT)
    for job in ('7190927', one['job'], transport['GPU_job']):
        assert observe(job) == ('COMPLETED', '0:0')
    assert one['status'] == 'verified_severity1_native_IPC_shadow' and one['verified_corruptions'] == 247
    assert one['steps'] == 236 and one['exact_start'] and one['exact_actions'] and one['exact_termination']
    assert transport['status'] == 'verified_accelerated_native_IPC_replay' and transport['exact_start']
    assert transport['experiment_contract_sha256'] == sha(SEVERITY8) and transport['exact_actions'] and transport['exact_termination']
    assert one['new_scored_rollouts'] == transport['new_scored_rollouts'] == 0
    plan = BASE / 'severity1_replay_plan.json'
    p = read(plan)
    assert p['identity_sha256'] == one['plan_sha256'] and p['library'] == eight['library']
    sources = (Path(__file__), SEVERITY8, SEVERITY1, TRANSPORT, plan, VENDOR,
               BASE / 'exact_glass.py', ROOT / 'alignment/v33/evaluate.py', Path(eight['library']))
    record = dict(utc=now(), status='only_noise_41_and_48_exact_renderer_qualified', severities=[1, 8],
                  library=eight['library'], source_sha256={str(f): sha(f) for f in sources},
                  unchanged_existing_evaluators=True)
    record['identity_sha256'] = digest(record)
    write(CONTRACT, record)


def checked(path):
    p = read(path)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['status'] == 'only_noise_41_and_48_exact_renderer_qualified' and p['severities'] == [1, 8]
    assert all(sha(filename) == h for filename, h in p['source_sha256'].items())
    return p


def render_server(pipe, suite, root, mode, contract):
    from v33.evaluate import render_server as native_renderer

    if suite != 'plus':
        return native_renderer(pipe, suite, root, mode)
    import bind_egl_cuda

    p = checked(contract)
    native_bind = bind_egl_cuda.bind_egl_to_current_cuda

    def bind_and_install(directory):
        evidence = native_bind(directory)
        import libero.libero.envs.env_wrapper as wrapper

        assert Path(wrapper.__file__).resolve() == VENDOR.resolve()
        original = wrapper.glass_blur
        fast = build_fast(p['library'], original)

        def glass(image, severity=1):
            return fast(image, severity) if severity in p['severities'] else original(image, severity)

        wrapper.glass_blur = glass
        write(Path(root) / 'glass_renderer_contract.json', dict(identity_sha256=p['identity_sha256'], severities=p['severities'],
                                                               native_device_binding=evidence))
        return evidence

    bind_egl_cuda.bind_egl_to_current_cuda = bind_and_install
    try:
        return native_renderer(pipe, suite, root, mode)
    finally:
        bind_egl_cuda.bind_egl_to_current_cuda = native_bind


def score_cases(*args, contract, **kwargs):
    import cosmos_eval_shard

    checked(contract)
    native_renderer = cosmos_eval_shard.render_server
    cosmos_eval_shard.render_server = partial(render_server, contract=str(contract))
    try:
        return cosmos_eval_shard.score_cases(*args, **kwargs)
    finally:
        cosmos_eval_shard.render_server = native_renderer


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', required=True, action='store_true')
    parser.parse_args()
    freeze()
