"""Measure the moving wrist cue through actual frozen physical action plans."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v263_wrist_mass_preserving import attention
from v464_projected_grasp_attention import probe as base
from v468_dynamic_wrist_grasp_prior import cue


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
ARMS = base.ARMS
read = base.read


def freeze():
    assert not PLAN.exists()
    fixed = base.checked()
    qualification = cue.probe.ROOT / 'cue_verified.json'
    geometry = read(qualification)
    assert geometry['cue_code'] == sha(cue.__file__) and geometry['wrist_hook_fixture']
    assert len(geometry['same_geometric_weights']) == 71 and geometry['plus_inputs'] == 0
    assert geometry['source'] == sha(cue.probe.ROOT / 'verified.json')
    p = {k:fixed[k] for k in ('archive', 'checkpoint', 'parts', 'pairs', 'leads', 'held', 'arms')}
    files = (Path(__file__), Path(base.__file__), base.PLAN, base.ROOT / 'verified.json', qualification,
             Path(cue.__file__), Path(cue.probe.__file__), Path(attention.__file__), ROOT / 'fixture.py',
             cue.probe.SUPPORT, cue.probe.cue.CAMERA, cue.probe.cue.SPLIT, ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch')
    p.update(sources={str(f):sha(f) for f in files}, plus_fit_inputs=0, optimizer_updates=0, new_rollouts=0,
             intervention='Task ellipsoid projected to current wrist using observed end-effector pose.',
             reference='Exact matched archive and frozen v184, using clean twin only in scoring.',
             control='Shift the task mask seven cells in both axes. Preserve wrist current mass and all other slots.')
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('DYNAMIC_WRIST_ACTION_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == value for f, value in p['sources'].items())
    return p


def actions(runtime, obs, seed, field):
    import torch

    regional = base.replay.slots.regional
    memory = regional.memory(runtime, obs, seed)
    actual = {'native':regional.action(runtime, obs, seed, memory).tolist()}
    areas = []
    for shifted, arm in enumerate(ARMS[1:]):
        offsets = field.weights(obs.instruction, obs.proprio, bool(shifted)).ravel()
        areas.append(int(np.count_nonzero(offsets)))
        weights = torch.from_numpy(offsets).to(memory[0].device)
        with attention.wrist_attention(runtime, weights) as calls:
            actual[arm] = regional.action(runtime, obs, seed, memory).tolist()
        assert len(calls) == (32 if areas[-1] else 0)
    assert areas[0] == areas[1]
    if not areas[0]:
        assert actual['native'] == actual[ARMS[1]] == actual[ARMS[2]]
    return actual, dict(task=field.by_instruction[obs.instruction][0], area=areas[0],
                        current_proprio=obs.proprio.tolist())


def render(part, suite, path):
    with patch.object(base, 'ROOT', ROOT):
        base.render(part, suite, path)


def run(part):
    entry = SimpleNamespace(name='v469_dynamic_wrist_readout.probe')
    with (patch.multiple(base, ROOT=ROOT, checked=checked, actions=actions, __spec__=entry),
          patch.object(base.cue, 'CleanExternalCue', cue.CleanWristCue)):
        base.run(part)


def check_geometry(geometry, field, instruction):
    assert geometry['task'] == field.by_instruction[instruction][0]
    position = np.asarray(geometry['current_proprio'], dtype=np.float32)
    assert position.shape == (8,) and np.isfinite(position).all()
    offsets = field.weights(instruction, position)
    assert geometry['area'] == int(np.count_nonzero(offsets))


def audit(job0, job1):
    p, archive = checked(), base.replay.slots.checked()
    previous = read(base.ROOT / 'verified.json')
    old = read(base.replay.slots.parent.OLD_ACTIONS)['rows']
    field = cue.CleanWristCue()
    rows, held, sources = {}, [], {}
    for part, job in enumerate((job0, job1)):
        base.slurm_done(job)
        file = ROOT / f'GPU_{job}' / 'completed.json'
        r = read(file)
        assert r['part'] == str(part) and r['plan'] == p['identity_sha256']
        assert r['optimizer_updates'] == r['plus_fit_inputs'] == r['new_rollouts'] == 0 and r['temporary_images_removed']
        assert len(r['render_receipts']) == 30
        assert all(sha(f) == h == archive['sources'][archive['archive_render'][Path(f).stem]]
                   for f, h in r['render_receipts'].items())
        assert set(r['rows']) == {f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        assert not rows.keys() & r['rows'].keys()
        rows.update(r['rows'])
        held.extend(r['held'])
        sources[str(file)] = sha(file)
    assert set(rows) == set(old) and len(rows) == 80 and len(held) == 20
    previous_held = {r['episode']:r for r in previous['held']}
    held_keys = ('episode', 'task', 'frame', 'split')
    assert sorted(tuple(r[k] for k in held_keys) for r in held) == sorted(tuple(r[k] for k in held_keys) for r in p['held'])
    instruction = {r[0]:name for name, r in field.by_instruction.items()}
    with patch.object(base.replay, 'ARMS', ARMS):
        for key, r in rows.items():
            prior = previous['rows'][key]
            assert all(r[k] == prior[k] for k in ('lead', 'task', 'seed', 'physics', 'instruction'))
            assert r['blocks']['native'] == old[key]['blocks']['ood']
            check_geometry(r['geometry'], field, r['instruction'])
            r['metrics'] = base.replay.metrics(r['blocks'], old[key]['blocks']['clean'])
        for r in held:
            prior = previous_held[r['episode']]
            assert r['blocks']['native'] == prior['blocks']['native'] and r['demonstrated'] == prior['demonstrated']
            check_geometry(r['geometry'], field, instruction[r['task']])
            r['metrics'] = base.replay.metrics(r['blocks'], r['demonstrated'])
        groups = {str(lead):[r for r in rows.values() if r['lead'] == lead] for lead in p['leads']}
        groups['clean_held'] = held
        stats = {name:dict(metrics=base.replay.summarize([r['metrics'] for r in group]),
                          active=sum(bool(r['geometry']['area']) for r in group),
                          median_cells=float(np.median([r['geometry']['area'] for r in group])))
                 for name, group in groups.items()}
    out = ROOT / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity_sha256'], sources=sources, rows=rows, held=held, summary=stats,
                    plus_fit_inputs=0, optimizer_updates=0, new_rollouts=0))
    print('DYNAMIC_WRIST_ACTION_VERIFIED', stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part', choices=('0', '1'))
    worker = sub.add_parser('render')
    worker.add_argument('part', choices=('0', '1'))
    worker.add_argument('suite', choices=('clean', 'plus'))
    worker.add_argument('path')
    review = sub.add_parser('audit')
    review.add_argument('job0')
    review.add_argument('job1')
    args = vars(cli.parse_args())
    {'freeze':freeze, 'run':run, 'render':render, 'audit':audit}[args.pop('stage')](**args)
