"""Compare calibrated and shifted cross-view links at 48 fixed background states."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v391_static_key_attention import background_probe as shared
from . import screen


PLAN = screen.BASE / 'paired_probe_plan.json'
ARCHIVE = shared.paired_states.ARCHIVE
TIMING_CASES = screen.BASE.parent / 'v184_query_free_wrist_policy/development/verified_shard0.json'


def freeze():
    assert not PLAN.exists()
    original, clean = shared.paired_states.checked(), screen.checked()
    assert original['checkpoint'] == clean['checkpoint']
    assert len(original['groups']) == 12 and all(len(v) == 2 for v in original['groups'].values())
    files = (Path(__file__), screen.BASE / 'PAIRED_GPU.sbatch', screen.PLAN, Path(shared.__file__),
             shared.paired_states.PLAN, shared.paired_states.SNAPSHOTS, ARCHIVE, TIMING_CASES)
    plan = dict(utc=now(), checkpoint=clean['checkpoint'], groups=original['groups'],
                scope='fixed exposed background diagnostic, no candidate selection',
                primary='first-four translation difference from native clean, calibrated versus shifted partner',
                optimizer_updates=0, scored_rollouts=0, sources={str(p): sha(p) for p in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    plan = screen.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in plan['sources'].items())
    return plan


def render(suite, directory):
    checked()
    with patch.object(shared.paired_states, 'BASE', screen.BASE):
        shared.paired_states.render(suite, directory)


def wrong_partner(runtime, current, seed, arm, strength):
    assert arm == screen.ARM
    with screen.links.attenuate(runtime.e.transformer, current, strength, wrong_partner=True):
        return screen.parent.native.memory(runtime, current, seed)


def timed_paths(runtime, strength, out):
    """Measure video encoding plus action sampling for both paths on the same GPU."""
    parent = screen.parent
    rows = [r for r in screen.read(TIMING_CASES)['rows'] if r['init_state_id'] == 7]
    assert len(rows) == 10 and len({r['task_index'] for r in rows}) == 10
    output = []
    for row in rows:
        observation = parent.observation(row)
        current = parent.CurrentObservation(*(observation[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
        seed = row['policy_seed']

        def call(level):
            features = screen.memory(runtime, current, seed, screen.ARM, level)
            return parent.native.action(runtime, current, seed, features)

        levels = {'native': 0., 'geometry': strength}
        fixtures = {arm: call(level) for arm, level in levels.items()}
        seconds = {arm: [] for arm in levels}
        for repeat in range(3):
            order = tuple(levels) if (row['task_index'] + repeat) % 2 == 0 else tuple(reversed(levels))
            for arm in order:
                torch.cuda.synchronize()
                started = perf_counter()
                value = call(levels[arm])
                torch.cuda.synchronize()
                seconds[arm].append(perf_counter() - started)
                assert (value == fixtures[arm]).all()
        output.append(dict(case=row['case_id'], seconds=seconds))
    medians = {arm: 1000 * median(median(row['seconds'][arm]) for row in output) for arm in ('native', 'geometry')}
    write(out / 'matched_timing_clean.json', dict(utc=now(), scope='warm video encoding and action sampling, no simulator or IPC',
          median_ms=medians, rows=output, optimizer_updates=0, scored_rollouts=0))


def summarize(rows):
    old = {r['case']: r for r in screen.read(ARCHIVE)['rows']}
    original = shared.summarize(rows)
    labels = {'static': 'calibrated', 'directional': 'shifted'}
    for phase, values in original.items():
        for kind in ('median', 'contrasts'):
            values[kind] = {k.replace('static', 'calibrated').replace('directional', 'shifted'): v
                            for k, v in values[kind].items()}
        paired = []
        for row in (x for x in rows if x['phase'] == phase):
            target = old[row['case']]['phases'][phase]['plans']['clean']
            paired.append((row, {label: shared.paired_states.first_four_error(row['candidate_background'][key], target)
                                 for key, label in labels.items()}))
        assert len(paired) == 24
        values['calibrated_minus_shifted'] = shared.paired_states.paired(paired, 'calibrated', 'shifted')
    return original


@torch.no_grad()
def run(audit_job):
    slurm_done(audit_job)
    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    proof = screen.BASE / 'verified.json'
    selection = screen.read(proof)
    assert selection['plan'] == screen.checked()['identity_sha256'] and selection['no_plus_inputs']
    strength = selection['selected'][screen.ARM]
    out = screen.BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    parent = screen.parent
    shifted = SimpleNamespace(ARM=screen.ARM, native=parent.native, CurrentObservation=parent.CurrentObservation,
                              memory=wrong_partner)
    with TemporaryDirectory(prefix='researcher_calibrated_links_', dir='/tmp') as scratch:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v392_geometry_video_links.paired_probe',
                            'render', suite, scratch], check=True)
        spec = parent.gallery.checked()
        runtime = parent.native.restored(out, plan, spec['source_checkpoint'], spec)
        stamp = parent.FrozenCheckpointFingerprint()
        before = stamp(runtime.model)
        assert before == spec['source_checkpoint']['fingerprint']
        runtime.model.eval().requires_grad_(False)
        timed_paths(runtime, strength, out)
        with patch.multiple(shared, screen=screen, directional=shifted):
            rows = shared.score(runtime, out, scratch, plan, {'directional': strength, 'static': strength})
        assert stamp(runtime.model) == before
    result = summarize(rows)
    for row in rows:
        for key in ('candidate_background', 'candidate_clean'):
            old = row[key]
            row[key] = {'calibrated': old['static'], 'shifted': old['directional']}
    write(out / 'completed_paired_probe.json', dict(utc=now(), plan=plan['identity_sha256'], selection=sha(proof),
          strength=strength, node=node['NodeList'], summary=result, rows=rows, optimizer_updates=0, scored_rollouts=0))
    print(result, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'render', 'run'))
    parser.add_argument('args', nargs='*')
    args = parser.parse_args()
    {'freeze': freeze, 'render': render, 'run': run}[args.mode](*args.args)
