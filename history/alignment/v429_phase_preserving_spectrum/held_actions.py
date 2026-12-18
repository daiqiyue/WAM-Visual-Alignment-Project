"""Measure original validation command fidelity with the clean spectrum operator."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

import numpy as np

from v33.common import sha, write
from v426_periodic_context_guard.periodic import label

from . import probe, spectrum


BASE = spectrum.BASE
read = probe.read


def annotate(current, operator):
    image, a = operator.corrected(current.instruction, 'image', current.image)
    wrist, b = operator.corrected(current.instruction, 'wrist_image', current.wrist_image)
    if image is current.image and wrist is current.wrist_image:
        return current, (a, b)
    return type(current)(image, wrist, current.proprio, current.instruction), (a, b)


def run():
    import torch
    from v6.data import Windows
    from v33.common import allocation
    from v124_future_noise_medoid.consensus import normalized_actions
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = probe.checked()
    point = probe.replay.checked()['source_checkpoint']
    spec = gallery.checked()
    assert spec['source_checkpoint'] == point
    out = BASE / f"HELD_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restored(out, {'checkpoint': point['receipt']['sha256']}, point, spec)
    fp = FrozenCheckpointFingerprint()
    assert fp(runtime.model) == point['fingerprint']
    runtime.model.eval().requires_grad_(False)
    operator = spectrum.Operator()
    data = Windows('validation')
    results = []
    assert len(data.episodes) == 71
    with torch.no_grad():
        for idx in range(142):
            item = data.get(idx)
            assert item['split'] == 'validation'
            current = item['current']
            alternate, scores = annotate(current, operator)
            task = operator.fit['instructions'][label(current.instruction)]
            group = operator.fit['task_bank'][str(task)]
            episode = item['episode_index']
            j = group['held_ids'].index(episode)
            for cam, score in zip(spectrum.CAMERAS, scores, strict=True):
                expected = group['cameras'][cam]['held_scores'][j][1 if idx % 2 == 0 else 3]
                np.testing.assert_allclose(score, expected, rtol=2e-6, atol=2e-6)
            seed = 246000 + 2000 * episode + item['current_index']
            a = runtime.predict_action(current, seed)
            b = runtime.predict_action(alternate, seed) if alternate is not current else a
            values = [normalized_actions(x, runtime.adapter.stats) for x in (a, b)]
            results.append(dict(episode=episode, frame=item['current_index'], seed=seed,
                                evaluations=[x.tolist() for x in values], modified=alternate is not current,
                                target=item['actions'].tolist(), action_mask=item['action_mask'].tolist(), scores=scores))
    assert len(results) == 142 and fp(runtime.model) == point['fingerprint']
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], checkpoint=point['receipt']['sha256'], rows=results,
                                       measured_scored_rollouts=0, optimizer_updates=0))
    print('CLEAN_COARSE_AMPLITUDE_ACTION_MEASURED', len(results), flush=True)


def audit(job):
    state = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True).strip()
    assert state == f'{job}|COMPLETED|0:0'
    p = BASE / f'HELD_{job}/completed.json'
    record = read(p)
    assert record['plan'] == probe.checked()['identity_sha256'] and record['measured_scored_rollouts'] == record['optimizer_updates'] == 0
    rows = record['rows']
    assert len(rows) == 142 and len({(r['episode'], r['frame']) for r in rows}) == 142
    assert len({r['episode'] for r in rows}) == 71
    values = []
    for row in rows:
        assert row['seed'] == 246000 + 2000 * row['episode'] + row['frame']
        actions = np.asarray(row['evaluations'], dtype=np.float64)
        assert actions.shape == (2, 8, 7) and np.isfinite(actions).all()
        if not row['modified']:
            np.testing.assert_array_equal(*actions)
        target = np.asarray(row['target'])[:, :6]
        mask = np.asarray(row['action_mask'], dtype=bool)[:, :6]
        error = np.abs(actions[..., :6] - target)
        first4 = error[:, :4][:, mask[:4]].mean(axis=1)
        values.append(dict(episode=row['episode'], frame=row['frame'], scores=row['scores'], modified_pixels=row['modified'],
                           changed_actions=not np.array_equal(*actions),
                           first4_mae=first4.tolist(), entire_mae=error[:, mask].mean(axis=1).tolist()))
    means = {key: np.mean([r[key] for r in values], axis=0).tolist() for key in ('first4_mae', 'entire_mae')}
    target = BASE / 'held_actions_verified.json'
    assert not target.exists()
    write(target, dict(source_sha256=sha(p), source=str(p), means=means,
                       modified_frames=sum(r['modified_pixels'] for r in values),
                       actions_changed=sum(r['changed_actions'] for r in values), rows=values))
    print('CLEAN_COARSE_AMPLITUDE_ACTION_VERIFIED', means, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('run')
    sub.add_parser('audit').add_argument('job')
    args = vars(cli.parse_args())
    {'run': run, 'audit': audit}[args.pop('stage')](**args)
