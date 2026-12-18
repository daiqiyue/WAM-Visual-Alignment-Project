"""Qualify two future-latent policies on the locked clean action windows."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v33.common import allocation, digest, now, sha, write
from v390_directional_camera_attention import screen as reference
from . import symmetry


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
read, gallery = reference.read, reference.gallery
RUN_ARMS, FRACTIONS = symmetry.ARMS, (.5,)


def freeze():
    assert not PLAN.exists()
    symmetry.fixture()
    upstream = reference.checked()
    source = (Path(__file__), Path(symmetry.__file__), BASE / 'development.py', reference.PLAN,
              *sorted(BASE.glob('*.sbatch')))
    p = {k: upstream[k] for k in ('checkpoint', 'fixture', 'input_hashes', 'validation',
                                  'required_clean_successes', 'clean_tolerance')}
    p.update(utc=now(), arms=symmetry.ARMS, fraction=.5, partner_offset=symmetry.PARTNER_OFFSET,
             scope='frozen flow pairing with an unchanged observed VAE on original clean validation',
             optimizer_updates=0, plus_inputs_for_selection=0, sources={str(f): sha(f) for f in source})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('FUTURE_NOISE_SYMMETRY_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['optimizer_updates'] == p['plus_inputs_for_selection'] == 0
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


@torch.no_grad()
def run():
    from v6.data import Windows
    from v34.evaluate_repair import test_ipc_equivalence
    from .development import Policy

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = reference.native.restored(out, plan, spec['source_checkpoint'], spec)
    stamp = reference.FrozenCheckpointFingerprint()
    fingerprint = stamp(rt.model)
    assert fingerprint == spec['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    record = plan['fixture']
    observed = reference.observation(record)
    assert observed['hashes'] == plan['input_hashes']
    obs = reference.CurrentObservation(*(observed[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    path = Path(record['metadata']).with_name('actions.npy')
    assert sha(path) == record['executed_action_array_sha256']
    archive = np.load(path, allow_pickle=False)[:8].copy()
    archive[:, 6] = archive[:, 6] < 0
    np.testing.assert_array_equal(rt.predict_action(obs, 7), archive)

    checks = []
    for seed in (7, 8, 9):
        inputs, branches, received = symmetry.memories(rt, obs, seed, RUN_ARMS)
        assert received == seed
        exact = symmetry.sample(rt, obs, seed, inputs)
        np.testing.assert_array_equal(exact, rt.predict_action(obs, seed))
        for arm, partner in branches.items():
            prediction, read_seed = symmetry.action(rt, obs, seed, arm)
            assert read_seed == seed
            np.testing.assert_array_equal(prediction, symmetry.sample(rt, obs, seed, inputs, partner))
        checks.append(symmetry.noise_checks(rt, obs, seed))
    assert len({c['future_noise_sha256']['native'] for c in checks}) == 3
    ipc = {}
    for arm in RUN_ARMS:
        test = Policy.__new__(Policy)
        test.runtime, test.calls, test.latencies = rt, 0, []
        test.case_id = test.dest = None
        test.recipe = {'arm': arm, 'fraction': .5}
        ipc_dir = out / arm
        ipc_dir.mkdir()
        ipc[arm] = test_ipc_equivalence(test, ipc_dir)
        assert ipc[arm]['bitwise_equal_physical_actions']
    write(out / 'runtime_checks.json', dict(native_exact=True, observed_video_seeds=checks, ipc=ipc))

    data = Windows('validation')
    rows = []
    for index in plan['validation']:
        item = data.get(index)
        assert item['split'] == 'validation'
        current, seed = item['current'], 168000 + index
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        started = perf_counter()
        primary, partners, received = symmetry.memories(rt, current, seed, RUN_ARMS)
        nominal = symmetry.sample(rt, current, seed, primary)
        assert received == seed
        results = {}
        for arm, partner in partners.items():
            value = symmetry.sample(rt, current, seed, primary, partner)
            results[arm] = dict(loss=losses(rt, value, item), changed=not np.array_equal(nominal, value))
        assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
        rows.append(dict(index=index, episode=item['episode_index'], base=losses(rt, nominal, item),
                         methods=results, seconds=perf_counter() - started))
        if len(rows) % 20 == 0:
            print('FUTURE_SYMMETRY_CLEAN', len(rows), flush=True)
    assert stamp(rt.model) == fingerprint
    write(out / 'completed.json', dict(utc=now(), node=node, plan=plan['identity_sha256'], rows=rows,
                                       no_plus_inputs=True, no_model_updates=True))


def audit(job):
    slurm_done(job)
    plan = checked()
    source = BASE / f'GPU_{job}' / 'completed.json'
    proof, checks = read(source), read(source.with_name('runtime_checks.json'))
    assert proof['plan'] == plan['identity_sha256'] and proof['no_plus_inputs'] and proof['no_model_updates']
    assert checks['native_exact'] and all(checks['ipc'][arm]['bitwise_equal_physical_actions'] for arm in RUN_ARMS)
    assert [x['index'] for x in proof['rows']] == plan['validation']
    cohorts = defaultdict(list)
    for row in proof['rows']:
        cohorts[row['episode']].append([row['base'], *[row['methods'][k]['loss'] for k in RUN_ARMS]])
    values = np.array([np.mean(x, axis=0) for x in cohorts.values()])
    assert values.shape == (71, 3, 2) and np.isfinite(values).all()
    scores = values.mean(0)
    result, selected = {}, {}
    for arm, pair in zip(RUN_ARMS, scores[1:], strict=True):
        changed = sum(r['methods'][arm]['changed'] for r in proof['rows'])
        eligible = bool(changed and np.all(pair <= plan['clean_tolerance'] * scores[0]))
        result[arm] = dict(mae=pair.tolist(), ratios=(pair / scores[0]).tolist(), changed=changed, eligible=eligible)
        if eligible:
            selected[arm] = .5
    out = BASE / 'verified.json'
    assert not out.exists()
    write(out, dict(utc=now(), job=job, plan=plan['identity_sha256'], clean_windows=142, clean_episodes=71,
                    native_score=scores[0].tolist(), variants=result, selected=selected, source=str(source),
                    source_sha256=sha(source), no_plus_inputs=True, no_model_updates=True))
    print('FUTURE_SYMMETRY_SELECTION', selected, result, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run', 'audit'))
    cli.add_argument('job', nargs='?')
    args = cli.parse_args()
    audit(args.job) if args.stage == 'audit' else {'freeze': freeze, 'run': run}[args.stage]()
