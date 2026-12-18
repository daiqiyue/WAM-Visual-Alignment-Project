"""Separate the two visual pathways of the native action cross-attention."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v325_temporal_background_causality import slots as upstream


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
COMMON = ROOT.parent / 'v445_archived_policy_coverage/completed.json'
read, regional = upstream.read, upstream.regional
BRANCHES = dict(keys=('to_k',), values=('to_v',), keys_and_values=('to_k', 'to_v'))
MODES = ('native', 'keys', 'values', 'keys_and_values', 'matched_clean')


@contextmanager
def substitute(blocks, raw, hybrid, paths):
    """Change input to selected projection calls while the rest of attention stays native."""
    trace, handles = [], []

    def redirect(module, args, reader, projection):
        memory, = args
        expected, alternate = raw[reader], hybrid[reader]
        assert memory.shape == expected.shape == alternate.shape == (1, 784, 2048)
        assert torch.equal(memory, expected)
        trace.append((reader, projection))
        return (alternate,)

    try:
        for i, layer in enumerate(blocks):
            assert layer.processor.__class__.__name__ == 'AttnProcessor2_0' and not layer.norm_cross
            for name in paths:
                mod = getattr(layer, name)
                handles.append(mod.register_forward_pre_hook(lambda m, a, i=i, n=name: redirect(m, a, i, n)))
        yield trace
    finally:
        for handle in handles:
            handle.remove()


def fixture():
    from torch import nn

    class AttnProcessor2_0:
        pass

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_k = nn.Identity()
            self.to_v = nn.Identity()
            self.processor = AttnProcessor2_0()
            self.norm_cross = None

    raw = torch.zeros((1, 784, 2048), dtype=torch.bfloat16)
    ref = torch.ones_like(raw)
    hybrid, = regional.swap([ref] * 8, [raw] * 8, upstream.INDICES['current_both'])[:1]
    assert torch.equal(hybrid[:, 392:], raw[:, 392:]) and torch.equal(hybrid[:, :392], ref[:, :392])
    mod = Fake()
    for paths in BRANCHES.values():
        with substitute([mod], [raw], [hybrid], paths) as trace:
            for name in ('to_k', 'to_v'):
                assert getattr(mod, name)(raw) is (hybrid if name in paths else raw)
        assert trace == [(0, name) for name in paths]
    assert mod.to_k(raw) is mod.to_v(raw) is raw


def freeze():
    assert not PLAN.exists()
    torch.set_num_threads(1)
    fixture()
    prior = upstream.checked()
    proof_path = upstream.BASE / 'verified.json'
    proof = read(proof_path)
    assert proof['plan'] == prior['identity_sha256'] and proof['measured_pairs'] == 80
    original_full = {}
    for path, checksum in proof['sources'].items():
        assert sha(path) == checksum
        original_full.update(read(path)['rows'])
    assert len(original_full) == 80
    hard = sorted(read(COMMON)['synopsis']['Background Textures']['failed_all'])
    assert len(hard) == 23 and set(hard) < set(prior['pairs'])
    keys = ('snapshot', 'renderer', 'checkpoint', 'pairs', 'parts', 'leads', 'archive_render')
    files = [Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch', upstream.PLAN, proof_path,
             upstream.parent.OLD_ACTIONS, COMMON, Path(upstream.__file__), Path(regional.__file__)]
    files.extend(Path(path) for path in (*proof['sources'], *prior['archive_render'].values()))
    plan = dict(**{k: prior[k] for k in keys}, sources={str(path): sha(path) for path in files},
                hard_cases=hard, historical_full_replacements=proof['sources'], branches=BRANCHES,
                primary='In the 23 historical common failures, late (16 steps to grip) first-four XYZ RMS vs matched clean.',
                secondary='All 40 paired cases, both leads; rotation RMS and first-four gripper disagreements kept separate.',
                interpretation='Privileged matched clean states isolate mechanisms. No clean twin is available for deployment.',
                optimizer_updates=0, new_scored_rollouts=0, plus_fit_inputs=0, formal_holdout_accessed=False)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('ACTION_KEY_VALUE_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    return p


def render(part, suite, scratch):
    checked()
    with patch.object(upstream, 'BASE', ROOT):
        upstream.render(part, suite, scratch)


def historical(plan):
    return {key: row for path in plan['historical_full_replacements'] for key, row in read(path)['rows'].items()}


def measure(rt, p, part, scratch, out, starts, archive):
    from wrappers.models import CurrentObservation

    original = read(upstream.parent.OLD_ACTIONS)['rows']
    old = historical(p)
    transformer = rt.model.action_model.native.model.transformer_blocks
    blocks = [transformer[2 * i].attn1 for i in range(8)]
    saved, clean_memory = {}, {}
    for case in p['parts'][part]:
        anchor = p['pairs'][case]
        instruction = starts['cases'][case]['actual']['instruction']
        assert instruction == starts['cases'][anchor]['actual']['instruction']
        with (np.load(scratch / f'{anchor}.npz', allow_pickle=False) as a,
              np.load(scratch / f'{case}.npz', allow_pickle=False) as b):
            for lead in p['leads']:
                key = f'{case}:{lead}'
                target = original[key]
                regional.check_pair((a, b), out, anchor, case, lead, target, p, archive)
                clean, perturbed = (CurrentObservation(*(bundle[f'{lead}_{name}'] for name in ('image', 'wrist', 'pose')),
                                                       instruction) for bundle in (a, b))
                seed = target['seed']
                if (anchor, lead) not in clean_memory:
                    clean_memory[anchor, lead] = regional.memory(rt, clean, seed)
                    np.testing.assert_array_equal(regional.action(rt, clean, seed, clean_memory[anchor, lead]),
                                                  target['blocks']['clean'])
                native = regional.memory(rt, perturbed, seed)
                clean_current = regional.swap(clean_memory[anchor, lead], native, upstream.INDICES['current_both'])
                assert all(torch.equal(x[:, 392:], y[:, 392:]) for x, y in zip(native, clean_current, strict=True))
                raw = regional.action(rt, perturbed, seed, native)
                np.testing.assert_array_equal(raw, target['blocks']['ood'])
                actions = dict(native=raw.tolist(), matched_clean=target['blocks']['clean'])
                counts = {}
                for name, paths in BRANCHES.items():
                    with substitute(blocks, native, clean_current, paths) as trace:
                        scored = regional.action(rt, perturbed, seed, native)
                    assert trace == [(i, path) for i in range(8) for path in paths] * 4
                    actions[name] = scored.tolist()
                    counts[name] = len(trace)
                np.testing.assert_array_equal(actions['keys_and_values'], old[key]['actions']['current_both'])
                saved[key] = dict(case=case, lead=lead, task=target['task'], physics=target['exact_physics'], seed=seed,
                                  routes=counts, actions=actions)
        if len(saved) % 10 == 0:
            print('ACTION_KEY_VALUE_COMPLETED_STATES', part, len(saved), flush=True)
    return saved


@torch.no_grad()
def run(part):
    from v259_gallery_attention import probe as gallery
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    spec = gallery.checked()
    point = spec['source_checkpoint']
    _, _, starts, archive = upstream.replay.inputs(p['snapshot'])
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp', prefix='researcher_action_key_value_') as scratch_dir:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v479_action_key_value.diagnose',
                            'render', part, suite, scratch_dir], check=True)
        receipts = {str(path): sha(path) for suite in ('clean', 'plus') for path in (out / suite).glob('*.json')
                    if path.stem in p['archive_render']}
        assert len(receipts) == 30
        assert all(p['sources'][p['archive_render'][Path(file).stem]] == h for file, h in receipts.items())
        runtime = regional.restored(out, p, point, spec)
        stamp = FrozenCheckpointFingerprint()
        before = stamp(runtime.model)
        assert before == point['fingerprint']
        runtime.model.requires_grad_(False)
        rows = measure(runtime, p, part, Path(scratch_dir), out, starts, archive)
        assert len(rows) == 40 and before == stamp(runtime.model)
    write(out / 'completed.json', dict(plan=p['identity_sha256'], part=part, rows=rows, render_receipts=receipts,
                                      frozen=True, optimizer_updates=0, new_scored_rollouts=0))


def action_metrics(array, target):
    value = np.asarray(array, dtype=np.float64)
    assert value.shape == target.shape == (8,7) and np.isfinite(value).all()
    delta = value[:4, :6] - target[:4, :6]
    return dict(xyz_rms=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                rotation_rms=float(np.sqrt(np.mean(delta[:, 3:] ** 2))),
                gripper_disagreement=int(np.sum((value[:4,6] > .5) != (target[:4,6] > .5))))


def audit(jobs):
    p = checked()
    original = read(upstream.parent.OLD_ACTIONS)['rows']
    old = historical(p)
    rows, sources = {}, {}
    for part, job in enumerate(jobs):
        slurm_done(job)
        src = ROOT / f'GPU_{job}/completed.json'
        packet = read(src)
        assert packet['part'] == str(part) and packet['plan'] == p['identity_sha256'] and packet['frozen']
        assert packet['optimizer_updates'] == packet['new_scored_rollouts'] == 0
        assert len(packet['render_receipts']) == 30 and all(sha(path) == h for path,h in packet['render_receipts'].items())
        assert set(packet['rows']) == {f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        assert not set(rows) & set(packet['rows'])
        sources[str(src)] = sha(src)
        for key, row in packet['rows'].items():
            anchor, arms = original[key], row['actions']
            assert row['physics'] == anchor['exact_physics'] and row['seed'] == anchor['seed'] and row['task'] == anchor['task']
            assert arms['native'] == anchor['blocks']['ood'] and arms['matched_clean'] == anchor['blocks']['clean']
            assert arms['keys_and_values'] == old[key]['actions']['current_both']
            assert row['routes'] == dict(keys=32, values=32, keys_and_values=64)
            clean = np.asarray(arms['matched_clean'], dtype=np.float64)
            rows[key] = dict(case=row['case'], task=row['task'], lead=row['lead'],
                             metrics={name:action_metrics(arms[name], clean) for name in MODES})
    assert set(rows) == set(original) == set(old) and len(rows) == 80
    table = {}
    for lead in p['leads']:
        all_rows = [row for row in rows.values() if row['lead'] == lead]
        for subset, values in (('all', all_rows), ('common_failures', [r for r in all_rows if r['case'] in p['hard_cases']])):
            table[f'{lead}_{subset}'] = dict(cases=len(values), modes={name: dict(
                mean_xyz_rms=float(np.mean([r['metrics'][name]['xyz_rms'] for r in values])),
                mean_rotation_rms=float(np.mean([r['metrics'][name]['rotation_rms'] for r in values])),
                first_four_gripper_disagreements=sum(r['metrics'][name]['gripper_disagreement'] for r in values),
                xyz_improved_vs_native=sum(r['metrics'][name]['xyz_rms'] < r['metrics']['native']['xyz_rms'] for r in values))
                for name in MODES})
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(plan=p['identity_sha256'], sources=sources, metrics=table, rows=rows,
                       optimizer_updates=0, new_scored_rollouts=0, privileged_diagnostic=True))
    print('ACTION_KEY_VALUE_VERIFIED', table, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part', choices=('0','1'))
    renderer = sub.add_parser('render')
    renderer.add_argument('part', choices=('0','1'))
    renderer.add_argument('suite', choices=('clean','plus'))
    renderer.add_argument('scratch')
    sub.add_parser('audit').add_argument('jobs', nargs=2)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'render': render, 'audit': audit}[args.pop('mode')](**args)
