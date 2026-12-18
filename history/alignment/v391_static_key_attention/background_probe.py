"""Compare clean-selected routes on the existing 48 matched pre-grasp states."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v377_temporal_background_transfer import probe as paired_states
from v390_directional_camera_attention import screen as directional
from . import screen


PLAN = screen.BASE / 'background_probe_plan.json'


def freeze():
    original = paired_states.checked()
    active = screen.checked()
    prior = directional.checked()
    assert original['checkpoint'] == active['checkpoint'] == prior['checkpoint']
    assert len(original['groups']) == 12 and all(len(v) == 2 for v in original['groups'].values())
    paths = (Path(__file__), screen.BASE / 'BACKGROUND_GPU.sbatch', screen.PLAN, directional.PLAN,
             paired_states.PLAN, paired_states.ARCHIVE, paired_states.SNAPSHOTS, Path(paired_states.__file__))
    plan = dict(utc=now(), checkpoint=active['checkpoint'], groups=original['groups'],
                phases=paired_states.prior.PHASES, scope='exposed fixed same-physics snapshots, diagnostic only',
                held_clean_only_for_selection=True, optimizer_updates=0, scored_rollouts=0,
                sources={str(p): sha(p) for p in paths})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('LOCKED_BACKGROUND_VIDEO_KEYS', plan['identity_sha256'], flush=True)


def checked():
    plan = screen.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == check for p, check in plan['sources'].items())
    assert plan['optimizer_updates'] == plan['scored_rollouts'] == 0 and plan['held_clean_only_for_selection']
    return plan


def render(suite, scratch):
    checked()
    with patch.object(paired_states, 'BASE', screen.BASE):
        paired_states.render(suite, scratch)


def action(rt, obs, seed, module, fraction):
    memory = module.memory(rt, obs, seed, module.ARM, fraction)
    return directional.native.action(rt, obs, seed, memory)


def score(rt, out, scratch, plan, levels):
    old = screen.read(paired_states.ARCHIVE)
    prior = paired_states.prior
    for p, expected in old['sources'].items():
        src = Path(p)
        assert sha(out / src.parent.name / src.name) == expected
    known = {r['case']: r for r in old['rows']}
    cases = prior.old.starts.checked()['cases']
    native = directional.native
    methods = {'directional': (directional, levels['directional']), 'static': (screen, levels['static'])}
    rows = []
    for clean, variants in plan['groups'].items():
        instruction = cases[clean]['actual']['instruction']
        cache = {}
        for case in variants:
            assert instruction == cases[case]['actual']['instruction']
            archived = known[case]
            with (np.load(Path(scratch) / f'{clean}.npz', allow_pickle=False) as u,
                  np.load(Path(scratch) / f'{case}.npz', allow_pickle=False) as v):
                for phase, expected in archived['phases'].items():
                    for name, suite, data in ((clean, 'clean', u), (case, 'plus', v)):
                        receipt = screen.read(out / suite / f'{name}.json')['frames'][phase]
                        assert receipt['exact_physics_hash'] == expected['physics']
                        prior.geometry.check_arrays(data, phase, receipt)
                    a, b = (directional.CurrentObservation(*(x[f'{phase}_{key}'] for key in ('image', 'wrist', 'pose')), instruction)
                            for x in (u, v))
                    seed = expected['seed']
                    assert np.array_equal(a.proprio, b.proprio)
                    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                    if phase not in cache:
                        cache[phase] = {arm: action(rt, a, seed, path, f) for arm, (path, f) in methods.items()}
                        nominal = native.action(rt, a, seed, native.memory(rt, a, seed))
                        np.testing.assert_array_equal(nominal, expected['plans']['clean'])
                    raw = native.action(rt, b, seed, native.memory(rt, b, seed))
                    np.testing.assert_array_equal(raw, expected['plans']['background'])
                    candidate = {arm: action(rt, b, seed, path, f) for arm, (path, f) in methods.items()}
                    assert all(torch.equal(a, b) for a, b in zip(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()), strict=True))
                    rows.append(dict(case=case, clean=clean, phase=phase, seed=seed, task=archived['task'],
                                     candidate_clean={k: x.tolist() for k, x in cache[phase].items()},
                                     candidate_background={k: x.tolist() for k, x in candidate.items()}))
    assert len(rows) == 48
    return rows


def summarize(rows):
    known = {r['case']: r for r in screen.read(paired_states.ARCHIVE)['rows']}
    stats = {}
    rms = paired_states.first_four_error
    for phase in paired_states.prior.PHASES:
        errors = []
        for r in (row for row in rows if row['phase'] == phase):
            ref = known[r['case']]['phases'][phase]['plans']
            metrics = {'native': rms(ref['background'], ref['clean'])}
            for label, actions in r['candidate_background'].items():
                own_clean = r['candidate_clean'][label]
                metrics[label] = rms(actions, ref['clean'])
                metrics[f'{label}_own_clean'] = rms(actions, own_clean)
                metrics[f'{label}_clean_change'] = rms(own_clean, ref['clean'])
            errors.append((r, metrics))
        assert len(errors) == 24
        stats[phase] = dict(median={k: float(np.median([x[k] for _, x in errors])) for k in errors[0][1]},
                            contrasts={a: paired_states.paired(errors, a, 'native') for a in
                                       ('directional', 'directional_own_clean', 'static', 'static_own_clean')})
    return stats


@torch.no_grad()
def run(audit_job):
    slurm_done(audit_job)
    allocation_status = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    files, levels = {}, {}
    for label, method in (('static', screen), ('directional', directional)):
        file = method.BASE / 'verified.json'
        receipt = screen.read(file)
        assert receipt['plan'] == method.checked()['identity_sha256'] and receipt['no_plus_inputs']
        files[label] = file
        levels[label] = receipt['selected'][method.ARM]
    out = screen.BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix='researcher_static_key_stages_', dir='/tmp') as scratch:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v391_static_key_attention.background_probe',
                            'render', suite, scratch], check=True)
        specs = directional.gallery.checked()
        rt = directional.native.restored(out, plan, specs['source_checkpoint'], specs)
        stamp = directional.FrozenCheckpointFingerprint()
        before = stamp(rt.model)
        assert before == specs['source_checkpoint']['fingerprint']
        rt.model.eval().requires_grad_(False)
        rows = score(rt, out, scratch, plan, levels)
        assert stamp(rt.model) == before
    stats = summarize(rows)
    write(out / 'completed_background_probe.json', dict(utc=now(), plan=plan['identity_sha256'], selected=levels,
          selection_sources={str(p): sha(p) for p in files.values()}, node=allocation_status['NodeList'],
          summary=stats, rows=rows, optimizer_updates=0, scored_rollouts=0))
    print(stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'render', 'run'))
    cli.add_argument('args', nargs='*')
    params = cli.parse_args()
    {'freeze': freeze, 'render': render, 'run': run}[params.mode](*params.args)
