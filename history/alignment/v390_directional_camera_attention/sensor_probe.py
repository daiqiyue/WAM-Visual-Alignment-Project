"""Measure the clean-selected setting on the 20 fixed paired sensor observations."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v325_temporal_background_causality.slots import INDICES
from v33.common import allocation, digest, now, sha, write
from v364_sensor_cross_view import diagnose as prior
from . import screen


PLAN = screen.BASE / 'sensor_probe_plan.json'


def freeze():
    assert not PLAN.exists()
    original = prior.checked()
    assert original['checkpoint'] == screen.checked()['checkpoint'] and len(original['items']) == 20
    files = (Path(__file__), screen.BASE / 'SENSOR_GPU.sbatch', screen.PLAN, prior.PLAN)
    plan = dict(utc=now(), cases=[v['cases'] for v in original['items']], checkpoint=original['checkpoint'],
                diagnostic_only=True, new_rollouts=0, optimizer_updates=0, sources={str(f): sha(f) for f in files},
                contrast='raw vs clean-approved same-weight attention attenuation; exact archived native action replay')
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def difference(a, b, position):
    vals = []
    for x, y in zip(a, b, strict=True):
        u, v = (t[:, position].float() for t in (x, y))
        denom = ((u.square().mean() + v.square().mean()) / 2).sqrt()
        vals.append(float((u - v).square().mean().sqrt() / denom))
    assert np.isfinite(vals).all()
    return vals


@torch.no_grad()
def run(audit_job):
    slurm_done(audit_job)
    plan = screen.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in plan['sources'].items()) and plan['diagnostic_only']
    clean = screen.read(screen.BASE / 'verified.json')
    assert clean['plan'] == screen.checked()['identity_sha256'] and clean['no_plus_inputs']
    selected = clean['selected'].get(screen.ARM)
    out = screen.BASE / f"SENSOR_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    if selected is None:
        write(out / 'not_run.json', dict(reason='No candidate was admitted by the locked clean validation',
                                        source=sha(screen.BASE / 'verified.json'), optimizer_updates=0, new_rollouts=0))
        return
    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original = prior.checked()
    spec = screen.gallery.checked()
    rt = screen.native.restored(out, plan, spec['source_checkpoint'], spec)
    stamp = screen.FrozenCheckpointFingerprint()
    fingerprint = stamp(rt.model)
    assert fingerprint == spec['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    slots = {name: torch.as_tensor(INDICES[name].copy(), device='cuda') for name in prior.SLOTS}
    rows = []
    for item, expected in zip(original['items'], plan['cases'], strict=True):
        assert item['cases'] == expected
        sample, histories, actions = [], {'native': [], 'candidate': []}, {'native': [], 'candidate': []}
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        for record in item['records']:
            obs = prior.sensory.observation(record)
            assert all(item['observations'][k] == h for k, h in obs['hashes'].items())
            current = screen.CurrentObservation(*(obs[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
            sample.append(current)
            seed = record['policy_seed']
            for variant, fraction in (('native', 0.), ('candidate', selected)):
                tokens = screen.memory(rt, current, seed, screen.ARM, fraction)
                command = screen.native.action(rt, current, seed, tokens)
                histories[variant].append(tokens)
                actions[variant].append(command)
            path = Path(record['metadata']).with_name('actions.npy')
            assert sha(path) == record['executed_action_array_sha256']
            saved = np.load(path, allow_pickle=False)[:8].copy()
            saved[:, 6] = saved[:, 6] < 0
            np.testing.assert_array_equal(actions['native'][-1], saved)
        assert np.array_equal(sample[0].wrist_image, sample[1].wrist_image)
        assert np.array_equal(sample[0].proprio, sample[1].proprio)
        assert not np.array_equal(sample[0].image, sample[1].image)
        assert all(torch.equal(a, b) for a, b in zip(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()), strict=True))
        comparisons = {arm: dict(slots={k: difference(*pair, ix) for k, ix in slots.items()},
                                  actions=prior.action_error(*actions[arm])) for arm, pair in histories.items()}
        rows.append(dict(cases=expected, task=item['records'][0]['task_index'], modes=comparisons))
        print('PAIRED_SENSOR', expected, flush=True)
    assert stamp(rt.model) == fingerprint
    totals = {arm: dict(slots={k: float(np.median([np.mean(r['modes'][arm]['slots'][k]) for r in rows])) for k in slots},
                       translation_rms=float(np.median([r['modes'][arm]['actions']['translation_rms'] for r in rows])))
              for arm in ('native', 'candidate')}
    write(out / 'completed.json', dict(utc=now(), plan=plan['identity_sha256'], node=node['NodeList'],
          clean_selection_sha256=sha(screen.BASE / 'verified.json'), fraction=selected, verified_archived_actions=40,
          summary=totals, rows=rows, optimizer_updates=0, new_rollouts=0))
    print(totals, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'run'))
    cli.add_argument('job', nargs='?')
    args = cli.parse_args()
    freeze() if args.mode == 'freeze' else run(args.job)
