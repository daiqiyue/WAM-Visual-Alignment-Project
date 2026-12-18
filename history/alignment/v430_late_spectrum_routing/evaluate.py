"""Keep v398 routing and add the locked spectrum correction after step 192."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v429_phase_preserving_spectrum import probe, spectrum


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
ARM = 'late_spectrum_route'
BRANCH = OUT / ARM
PLAN = BRANCH / 'plan.json'
OLD = BASE.parent / 'v398_texture_rank_routing'
REFERENCE = OLD / 'development/texture_rank_router'
SWITCH_STEP = 192
BLOCK = 8
read = probe.read


def proof_rows():
    return [r for i in range(7) for r in read(REFERENCE / f'verified_shard{i}.json')['rows']]


def freeze():
    spectrum.fixture()
    assert ARM.replace('_', '').isascii() and ARM.replace('_', '').isalpha() and ARM.islower()
    assert SWITCH_STEP % BLOCK == 0 and SWITCH_STEP > 0
    calibration = spectrum.Operator().fit
    assert calibration['new_optimizer_updates'] == calibration['plus_inputs'] == 0
    before = read(REFERENCE / 'plan.json')
    verified = OLD / 'verified_direct.json'
    evidence = probe.BASE / 'verified.json'
    held_evidence = probe.BASE / 'held_actions_verified.json'
    held = read(held_evidence)
    assert len(held['rows']) == 142 and held['source_sha256'] == sha(held['source'])
    measure = read(evidence)
    assert measure['plan'] == probe.checked()['identity_sha256'] and measure['direct_scored_rollouts'] == 0
    groups = measure['summaries']
    # The new hypothesis uses the measured later state. Keep the early failure in the record.
    assert not measure['on_policy_candidate_promising']
    assert all(a < b for a, b in zip(groups[str(SWITCH_STEP)]['dual']['mean'], groups[str(SWITCH_STEP)]['native']['mean'], strict=True))
    baseline = read(verified)
    assert baseline['actual_direct_trials'] == 140 and baseline['fully_matches_routed_archives']
    bookkeeping = proof_rows()
    assert before['cases'] == [r['case_id'] for r in bookkeeping]
    assert len(bookkeeping) == len({r['case_id'] for r in bookkeeping}) == 140
    assert sum(r['success'] for r in bookkeeping if r['suite'] == 'plus') == 73
    files = (Path(__file__), *sorted(BASE.glob('*.sbatch')), REFERENCE / 'plan.json', verified, evidence, held_evidence,
             spectrum.FIT, Path(spectrum.__file__), Path(spectrum.periodic.__file__),
             OLD / 'gate.py', OLD / 'fit_plan.json', OLD / 'calibration.json', OLD / 'signatures.npz', OLD / 'development.py',
             *(REFERENCE / f'verified_shard{i}.json' for i in range(7)))
    p = {k: before[k] for k in ('point', 'cases', 'protocol', 'replan_steps', 'renderer', 'clean_fixture')}
    p.update(utc=now(), arm=ARM, calibration=sha(spectrum.FIT), activation_step=SWITCH_STEP,
             comparator='v398 first-frame texture gate and two original frozen checkpoints',
             development_only=True, design_informed_by_existing_development_diagnostic=True, new_optimizer_updates=0,
             fitting_plus_inputs=0, formal_cases=0, shared_writes=0, sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    BRANCH.mkdir(parents=True, exist_ok=True)
    assert not PLAN.exists()
    write(PLAN, p)
    print('LATE_SPECTRUM_DIRECT_LOCKED', p['identity_sha256'], flush=True)


def serve(shard, audit_job=None):
    import torch
    from v166_clean_object_motion_readout.probe import slurm_done
    from v398_texture_rank_routing import development as texture

    prior, timed = texture.evaluator.prior, texture.TIMED_POLICY
    endpoint = prior.endpoint

    class Policy(timed):
        def __init__(self, runtime, arm):
            super().__init__(runtime, arm)
            for name, parameter in runtime.model.named_parameters():
                if name in runtime.pair_names:
                    parameter.requires_grad_(True)
            with torch.no_grad():
                self.weights = texture.mix.PairedMemory(runtime, texture.mix.checked())
            self.router = texture.gate.Gate()
            self.visual = spectrum.Operator()

        @torch.no_grad()
        def action(self, current, seed):
            chunk = self.calls
            preflight = getattr(self, 'ipc_preflight_active', False)
            if preflight:
                return timed.action(self, current, seed)
            if chunk == 0:
                choose_donor, score = self.router.decide(current.image, current.instruction)
                self.choice = 'donor' if choose_donor else 'anchor'
                write(self.dest / 'episode_route.json', dict(mode=self.choice, score=score, first_observation_only=True))
            alternate, edits = current, dict.fromkeys(spectrum.CAMERAS, 0)
            if chunk * BLOCK >= SWITCH_STEP:
                adjusted = {}
                for cam in spectrum.CAMERAS:
                    raw = getattr(current, cam)
                    image, _ = self.visual.corrected(current.instruction, cam, raw)
                    edits[cam] = int(np.count_nonzero(np.any(image != raw, axis=-1)))
                    adjusted[cam] = image
                if any(edits.values()):
                    alternate = type(current)(adjusted['image'], adjusted['wrist_image'], current.proprio, current.instruction)
            predict = self.runtime.predict_action
            seeds = []

            def routed(obs, key):
                assert obs is current and key == seed + chunk
                action, actual_seed = texture.execute(self.runtime, self.weights, alternate, key, self.choice, predict)
                seeds.append(actual_seed)
                return action

            with patch.object(self.runtime, 'predict_action', routed):
                action = timed.action(self, current, seed)
            assert seeds == [seed + chunk] and self.calls == chunk + 1
            with (self.dest / 'late_spectrum.jsonl').open('a') as log:
                log.write(json.dumps(dict(chunk=chunk, seed=seeds[0], choice=self.choice, edits=edits)) + '\n')
            return action

    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=(ARM,), Policy=Policy):
        if audit_job is None:
            prior.score(ARM, shard)
        else:
            slurm_done(audit_job)
            with prior.evaluator(ARM):
                p, protocol = endpoint.RUNNER.checked()
                endpoint.RUNNER.audit(shard, audit_job, p, protocol)


def compare():
    plan = read(PLAN)
    baseline = {r['case_id']: r for r in proof_rows()}
    from v426_periodic_context_guard.screen import array_hash

    rows, checked_blocks = [], 0
    for shard in range(7):
        proof = BRANCH / f'verified_shard{shard}.json'
        if not proof.exists():
            continue
        batch = read(proof)
        assert batch['eval_plan_sha256'] == plan['identity_sha256']
        assert [r['case_id'] for r in batch['rows']] == plan['cases'][20 * shard:20 * (shard + 1)]
        for row in batch['rows']:
            case = row['case_id']
            old = baseline[case]
            assert all(row[k] == old[k] for k in ('protocol_sha256', 'task_index', 'category', 'policy_seed', 'checkpoint_sha256', 'init_state_id'))
            candidate, reference = (Path(r['metadata']).parent for r in (row, old))
            guards = [read(d / 'canonical_start_guard.json') for d in (candidate, reference)]
            assert all(g['passed'] for g in guards) and guards[0]['actual'] == guards[1]['actual']
            policy = read(candidate / 'episode_route.json')
            assert policy == read(reference / 'episode_route.json')
            commands = np.load(candidate / 'actions.npy', allow_pickle=False)
            original = np.load(reference / 'actions.npy', allow_pickle=False)
            traces, actions = ([json.loads(s) for s in (candidate / name).read_text().splitlines()]
                               for name in ('late_spectrum.jsonl', 'action_trace.jsonl'))
            assert len(traces) == len(actions) == (len(commands) + BLOCK - 1) // BLOCK
            for i, (trace, action) in enumerate(zip(traces, actions, strict=True)):
                assert trace['chunk'] == action['chunk'] == i and trace['seed'] == row['policy_seed'] + i
                assert trace['choice'] == policy['mode']
                assert i * BLOCK >= SWITCH_STEP or not any(trace['edits'].values())
                block = commands[i * BLOCK:(i + 1) * BLOCK].copy()
                block[:, 6] = block[:, 6] < 0
                if len(block) == BLOCK:
                    assert array_hash(block) == action['action_sha256']
                    checked_blocks += 1
            active = [t['chunk'] * BLOCK for t in traces if any(t['edits'].values())]
            if not active:
                np.testing.assert_array_equal(commands, original, err_msg=case)
                assert row['success'] == old['success']
            else:
                boundary = active[0]
                assert SWITCH_STEP <= boundary < min(len(commands), len(original))
                np.testing.assert_array_equal(commands[:boundary], original[:boundary], err_msg=case)
            rows.append(dict(case=case, category=row['category'], task=row['task_index'], routed=policy['mode'],
                             first_image_edit=(active[0] if active else None), edited_blocks=len(active),
                             success=bool(row['success']), baseline=bool(old['success']), metadata=row['metadata']))
    assert rows
    groups = defaultdict(list)
    for row in rows:
        groups[row['category']].append(row)
        if row['category'] != 'Clean':
            groups['Plus'].append(row)
    summary = {k: dict(cases=len(v), candidate=sum(r['success'] for r in v), v398=sum(r['baseline'] for r in v),
                       affected=sum(r['first_image_edit'] is not None for r in v),
                       gains=[r['case'] for r in v if r['success'] and not r['baseline']],
                       losses=[r['case'] for r in v if r['baseline'] and not r['success']]) for k, v in groups.items()}
    target = BASE / f'verified_{len(rows):03d}.json'
    assert not target.exists()
    write(target, dict(plan=plan['identity_sha256'], results=summary, rows=rows, full_action_blocks_checked=checked_blocks))
    print('LATE_SPECTRUM_DIRECT_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('compare')
    sub.add_parser('score').add_argument('shard', type=int)
    audit = sub.add_parser('audit')
    audit.add_argument('shard', type=int)
    audit.add_argument('audit_job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'compare': compare, 'score': serve, 'audit': serve}[args.pop('stage')](**args)
