"""Direct paired clean and sensor evaluation with only translation replaced."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v426_periodic_context_guard import periodic, screen


BASE = Path(__file__).resolve().parent
ARM = 'periodic_translation'
BRANCH = BASE / 'development' / ARM
PLAN = BRANCH / 'plan.json'
ANCHOR_PLAN = BASE.parent / 'v425_clean_trajectory_switch/development/clean_trajectory_switch/plan.json'
BEST = BASE.parent / 'v398_texture_rank_routing/verified_actual_prefix_140.json'
OBSERVED = screen.BASE / 'verified_actions.json'
read, sha, write = periodic.read, periodic.sha, periodic.write_new


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def merge(original, filtered):
    assert original.shape == filtered.shape == (8, 7)
    result = original.copy()
    result[:, :3] = filtered[:, :3]
    return result


def freeze():
    periodic.fixture()
    original = read(ANCHOR_PLAN)
    assert original['identity_sha256'] == digest({k: v for k, v in original.items() if k != 'identity_sha256'})
    observed = read(OBSERVED)
    assert observed['plan'] == sha(screen.PLAN) and observed['scored_rollouts'] == 0
    fit = read(periodic.FIT)
    assert fit['source_sha256'] == sha(periodic.__file__) and fit['optimizer_updates'] == fit['plus_inputs'] == 0
    raw = np.arange(56).reshape((8, 7))
    changed = merge(raw, raw + 100)
    np.testing.assert_array_equal(changed[:, :3], raw[:, :3] + 100)
    np.testing.assert_array_equal(changed[:, 3:], raw[:, 3:])
    rows = screen.cohort()
    assert original['cases'] == [r['case_id'] for r in rows] and all(r['protocol_sha256'] == original['protocol'] for r in rows)
    subset = [r['case_id'] for r in rows if r['category'] in ('Clean', 'Sensor Noise')]
    assert sum(r['category'] == 'Clean' for r in rows) == 20 and len(subset) == 60
    files = (Path(__file__), *sorted(BASE.glob('*.sbatch')), Path(periodic.__file__), Path(screen.__file__), periodic.FIT,
             OBSERVED, screen.PLAN, ANCHOR_PLAN, BEST,
             *(screen.ANCHOR / f'verified_shard{i}.json' for i in range(7)))
    plan = {k: original[k] for k in ('point', 'cases', 'protocol', 'clean_fixture', 'renderer', 'replan_steps')}
    plan.update(arm=ARM, selected=subset, source_perturbation_restriction='evaluation only: clean and all 40 exposed sensor cases',
                edits='replace only xyz from filtered full action block, when at least one current RGB pixel is edited',
                calibration='unchanged original clean v426 thresholds; no fitted parameters',
                timing='same native video and action seeds in both passes; eight commands at each replan',
                shared_writes=0, new_policy_updates=0, formal_cases=0,
                sources={str(p): sha(p) for p in files})
    plan['identity_sha256'] = digest(plan)
    BRANCH.mkdir(parents=True, exist_ok=True)
    write(PLAN, plan)
    print('PERIODIC_TRANSLATION_LOCKED', plan['identity_sha256'], flush=True)


def selected(protocol, shard):
    filtered = [r for r in protocol['cases'] if r['category'] in ('Clean', 'Sensor Noise')]
    assert [r['case_id'] for r in filtered] == read(PLAN)['selected']
    assert 0 <= shard <= 2
    return filtered[20 * shard:20 * (shard + 1)]


def serve(shard, audit_job=None):
    import torch
    from v166_clean_object_motion_readout.probe import slurm_done
    from v398_texture_rank_routing import development as prior_texture

    prior = prior_texture.evaluator.prior
    endpoint = prior.endpoint
    timed = prior_texture.TIMED_POLICY

    class Policy(timed):
        def __init__(self, runtime, arm):
            super().__init__(runtime, arm)
            self.fit = read(periodic.FIT)

        @torch.no_grad()
        def action(self, current, seed):
            if getattr(self, 'ipc_preflight_active', False):
                return timed.action(self, current, seed)
            chunk = self.calls
            task = self.fit['tasks'][periodic.label(current.instruction)]
            variants = screen.adjusted({cam: getattr(current, cam) for cam in periodic.CAMERAS},
                                       self.fit['thresholds'][str(task)])
            edits = {k: v['changed_pixels'] for k, v in variants.items()}
            output, seen = {}, []
            predict, prepare = self.runtime.predict_action, self.runtime.prepare_current

            def trace(obs, key, *args, **kwargs):
                assert key == seed + chunk
                value = prepare(obs, key, *args, **kwargs)
                seen.append(value['seed'])
                return value

            def inference(observation, key):
                assert observation is current
                with patch.object(self.runtime, 'prepare_current', trace):
                    original = predict(current, key)
                    if any(edits.values()):
                        alternate = type(current)(*(variants[k]['image'] for k in periodic.CAMERAS),
                                                  current.proprio, current.instruction)
                        final = merge(original, predict(alternate, key))
                    else:
                        final = original
                output.update(original_fixed_block=original[:, 3:].tolist(),
                              action_changed=not np.array_equal(final, original), actual_video_seeds=seen)
                assert seen == [seed + chunk] * (1 + any(edits.values()))
                return final

            with patch.object(self.runtime, 'predict_action', inference):
                action = timed.action(self, current, seed)
            with (self.dest / 'translation_route.jsonl').open('a') as log:
                log.write(json.dumps(dict(chunk=chunk, edits=edits, **output)) + '\n')
            return action

    with (patch.multiple(prior, BASE=BASE, OUT=BRANCH.parent, ARMS=(ARM,), Policy=Policy),
          patch.object(endpoint.RUNNER.reference, 'cases_for_shard', selected)):
        if audit_job is None:
            prior.score(ARM, shard)
        else:
            slurm_done(audit_job)
            with prior.evaluator(ARM):
                p, protocol = endpoint.RUNNER.checked()
                endpoint.RUNNER.audit(shard, audit_job, p, protocol)


def compare():
    plan = read(PLAN)
    original = {r['case_id']: r for r in screen.cohort()}
    best = {r['case']: r['success'] for r in read(BEST)['rows']}
    rows, blocks = [], 0
    for shard in range(3):
        proof = BRANCH / f'verified_shard{shard}.json'
        if not proof.exists():
            continue
        acceptance = read(proof)
        cases = acceptance['rows']
        assert [r['case_id'] for r in cases] == plan['selected'][20 * shard:20 * (shard + 1)]
        assert acceptance['eval_plan_sha256'] == plan['identity_sha256']
        for row in cases:
            case = row['case_id']
            native = original[case]
            assert all(row[key] == native[key] for key in ('category', 'task_index', 'protocol_sha256', 'policy_seed', 'checkpoint_sha256'))
            path, anchor = (Path(r['metadata']).parent for r in (row, native))
            current, reference = (read(p / 'canonical_start_guard.json') for p in (path, anchor))
            assert current['passed'] and reference['passed'] and current['actual'] == reference['actual']
            a, b = (np.load(p / 'actions.npy', allow_pickle=False) for p in (path, anchor))
            choices, actions = ([json.loads(line) for line in (path / file).read_text().splitlines()]
                                for file in ('translation_route.jsonl', 'action_trace.jsonl'))
            assert len(choices) == len(actions) == (len(a) + 7) // 8
            for index, (choice, trace) in enumerate(zip(choices, actions, strict=True)):
                assert choice['chunk'] == trace['chunk'] == index
                edited = any(choice['edits'].values())
                assert choice['actual_video_seeds'] == [row['policy_seed'] + index] * (1 + edited)
                assert edited or not choice['action_changed']
                value = a[8 * index:8 * (index + 1)].copy()
                value[:, 6] = value[:, 6] < 0
                fixed = np.asarray(choice['original_fixed_block'], dtype=value.dtype)[:len(value)]
                np.testing.assert_array_equal(value[:, 3:], fixed, err_msg=case)
                if len(value) == 8:
                    assert screen.array_hash(value) == trace['action_sha256']
                    blocks += 1
            first = next((8 * v['chunk'] for v in choices if v['action_changed']), None)
            if first is None:
                np.testing.assert_array_equal(a, b, err_msg=case)
                assert row['success'] == native['success']
            else:
                assert first < min(len(a), len(b))
                np.testing.assert_array_equal(a[:first], b[:first], err_msg=case)
            rows.append(dict(case=case, task=row['task_index'], category=row['category'], success=bool(row['success']),
                             native=bool(native['success']), texture=bool(best[case]), steps=row['steps'],
                             first_action_edit_step=first, edited_blocks=sum(any(v['edits'].values()) for v in choices),
                             metadata=row['metadata']))
    assert rows
    tables = {}
    for cat in ('Clean', 'Sensor Noise'):
        group = [r for r in rows if r['category'] == cat]
        if not group:
            continue
        c = Counter(len=len(group), success=sum(r['success'] for r in group), changed=sum(r['first_action_edit_step'] is not None for r in group),
                    baseline=sum(r['native'] for r in group), texture=sum(r['texture'] for r in group))
        tables[cat] = dict(counts=c, gains=[r['case'] for r in group if r['success'] and not r['native']],
                           losses=[r['case'] for r in group if r['native'] and not r['success']])
    write(BASE / f'verified_{len(rows):03d}.json', dict(plan=plan['identity_sha256'], rows=rows,
          results=tables, verified_full_blocks=blocks, original_rotation_gripper_preserved_at_actual_state=True))
    print('PERIODIC_TRANSLATION_VERIFIED', len(rows), tables, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='operation', required=True)
    for name in ('freeze', 'compare'):
        cmds.add_parser(name)
    cmds.add_parser('score').add_argument('shard', type=int)
    audit = cmds.add_parser('audit')
    audit.add_argument('shard', type=int)
    audit.add_argument('audit_job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'compare': compare, 'score': serve, 'audit': serve}[args.pop('operation')](**args)
