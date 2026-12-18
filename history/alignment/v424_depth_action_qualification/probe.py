"""Move only native wrist attention to test whether the depth target affects actions."""

from argparse import ArgumentParser
from math import log
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v420_four_step_feedback import evaluate as native_reference
from v423_depth_target_readout import probe as geometry


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARMS = ('native', 'appearance', 'combined', 'shifted_height')
read = geometry.read


def bias(peak):
    y, x = np.indices((14, 14))
    row, col = divmod(peak, 14)
    values = log(2) * np.exp(-.5 * ((y - row)**2 + (x - col)**2))
    assert values.max() - values.min() <= log(2) and values.argmax() == peak
    return values.ravel()


def freeze(held_job):
    slurm_done(held_job)
    source = geometry.BASE / f'GPU_{held_job}/completed.json'
    decision = read(source)
    old = geometry.checked()
    baseline, _ = native_reference.checked()
    assert decision['plan'] == old['identity_sha256'] and len(decision['rows']) == 47 and decision['suite'] == 'held'
    assert baseline['checkpoint']['step'] == 10000
    assert old['new_optimizer_updates'] == old['scored_rollouts'] == decision['policy_updates'] == decision['scored_rollouts'] == 0
    assert set(r['row'] for r in decision['rows']) == set(range(47))
    zero, last = bias(0), bias(195)
    np.testing.assert_array_equal(zero, last[::-1])
    assert bias(103)[103] == log(2)
    all_inputs = (Path(__file__), *BASE.glob('*.sbatch'), geometry.PLAN, source, native_reference.PLAN)
    plan = dict(utc=now(), source=str(source), checkpoint=baseline['checkpoint'], comparisons=ARMS,
                source_sha256=sha(source), case_count=len(decision['rows']), maximum_odds_ratio=2,
                gaussian_sigma_cells=1, episodes=len({r['episode'] for r in decision['rows']}),
                no_plus_used=True, policy_updates=0, new_rollouts=0, sources={str(p): sha(p) for p in all_inputs})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('DEPTH_ACTION_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['no_plus_used'] and plan['policy_updates'] == plan['new_rollouts'] == 0
    assert all(sha(p) == h for p, h in plan['sources'].items())
    return plan


def run():
    import torch
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions
    from v259_gallery_attention import probe as gallery
    from v263_wrist_mass_preserving.attention import wrist_attention
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    point, source = p['checkpoint'], gallery.checked()
    assert point == source['source_checkpoint']
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    agent = native.restored(out, {'checkpoint': point['receipt']['sha256']}, point, source)
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(agent.model) == point['fingerprint']
    agent.model.eval().requires_grad_(False)
    data = Windows('validation')
    case_plan = read(p['source'])['rows']
    windows = {r['episode_index']: r for r in data.episodes}
    rows = []
    with torch.no_grad():
        for row in case_plan:
            ep, frame = row['episode'], row['frame']
            item = data.at(dict(episode_index=ep, frame=frame, task_index=windows[ep]['task_index'], split='validation'))
            assert item['episode_index'] == ep and item['current_index'] == frame and item['split'] == 'validation'
            current = item['current']
            seed = 246000 + 2000 * ep + frame
            before = agent.predict_action(current, seed)
            predictions = {'native': normalized_actions(before, agent.adapter.stats).tolist()}
            for arm in ARMS[1:]:
                with wrist_attention(agent, torch.as_tensor(bias(row['peaks'][arm]), dtype=torch.float32, device='cuda')) as calls:
                    value = agent.predict_action(current, seed)
                assert calls == list(range(8)) * 4
                predictions[arm] = normalized_actions(value, agent.adapter.stats).tolist()
            np.testing.assert_array_equal(agent.predict_action(current, seed), before)
            rows.append(dict(episode=ep, frame=frame, seed=seed, peaks=row['peaks'], actions=predictions,
                             target=item['actions'].tolist(), valid=item['action_mask'].astype(bool).tolist()))
    assert len(rows) == p['case_count'] and fingerprint(agent.model) == point['fingerprint']
    write(out / 'completed.json', dict(plan=p['identity_sha256'], rows=rows, restored=True, no_policy_updates=True))
    print('DEPTH_ACTION_MEASURED', len(rows), flush=True)


def audit(job):
    p = checked()
    slurm_done(job)
    output = BASE / f'GPU_{job}/completed.json'
    result = read(output)
    assert result['plan'] == p['identity_sha256'] and result['restored'] and result['no_policy_updates']
    prior = read(p['source'])['rows']
    for row, known in zip(result['rows'], prior, strict=True):
        ep, frame = row['episode'], row['frame']
        assert (ep, frame, row['peaks']) == (known['episode'], known['frame'], known['peaks'])
        assert row['seed'] == 246000 + 2000 * ep + frame
        target, valid = np.asarray(row['target'])[:, :6], np.asarray(row['valid'], dtype=bool)[:, :6]
        row['loss'] = {}
        for arm, value in row['actions'].items():
            error = np.abs(np.asarray(value)[:, :6] - target)
            assert error.shape == valid.shape == (8, 6) and np.isfinite(error).all()
            row['loss'][arm] = [float(error[valid].mean()), float(error[:4][valid[:4]].mean())]
    rows = result['rows']
    episodes = sorted({r['episode'] for r in rows})
    means = np.asarray([[np.mean([r['loss'][arm] for r in rows if r['episode'] == ep], axis=0) for arm in ARMS] for ep in episodes])
    scores = dict(zip(ARMS, means.mean(axis=0).tolist(), strict=True))
    assert len(episodes) == p['episodes'] == 24
    use = sum(r['actions']['combined'] != r['actions']['appearance'] for r in rows)
    rng = np.random.default_rng(424)
    draws = rng.integers(len(episodes), size=(3000, len(episodes)))
    differences = {arm: np.quantile((means[:, 2] - means[:, i])[draws].mean(axis=1), [.025, .975], axis=0).tolist()
                   for i, arm in enumerate(ARMS) if arm != 'combined'}
    write(BASE / 'verified.json', dict(utc=now(), plan=p['identity_sha256'], actual_windows=len(rows), episodes=len(episodes),
             scores=scores, combined_different_actions_vs_appearance=use, descriptive_clean_diff_interval=differences,
             input_sha256=sha(output), rows=rows, optimizer_updates=0, new_policy_rollouts=0))
    print('DEPTH_ACTION_VERIFIED', scores, 'changed', use, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('freeze').add_argument('held_job')
    stages.add_parser('run')
    stages.add_parser('audit').add_argument('job')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
