"""At a fixed step, release a verified visual rescue back to raw Plus RGB."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v415_visual_recovery_bound import probe as replay


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
COMPLETE = replay.BASE / 'verified.json'
START = 64
CUTOFFS = (128, 256)
CONDITIONS = tuple((f'until_{cut}', START, cut) for cut in CUTOFFS)
BLOCK, HORIZON = replay.BLOCK, replay.HORIZON
read = replay.read


def freeze():
    old = replay.checked()
    proof = read(COMPLETE)
    assert proof['plan'] == old['identity_sha256'] and proof['privileged_diagnostic']
    assert proof['results']['both_64'] == {'success': 19, 'complete': 24}
    early = {r['case']: r for r in proof['rows'] if r['condition'] == 'both_64'}
    assert set(early) == set(old['cases']) and len(early) == 24
    assert all(cut % BLOCK == START % BLOCK == 0 and START < cut < HORIZON for cut in CUTOFFS)
    assert all(sha(r['actions']) == r['actions_sha256'] for r in early.values())
    files = (Path(__file__), *sorted(BASE.glob('*.sbatch')), Path(replay.__file__), replay.PLAN, COMPLETE,
             *(Path(r['actions']) for r in early.values()))
    p = dict(utc=now(), source_checkpoint=old['source_checkpoint'], source_plan_sha256=old['identity_sha256'],
             cases=old['cases'], shards=old['shards'], archived_rescue=early,
             conditions=CONDITIONS, scores_only_privileged_diagnostics=True, new_optimizer_updates=0,
             plus_inputs_for_fit=0, formal_cases=0, direct_new_policy_scores=0,
             reused_terminal_rule='archived both_64 terminated at or before cut; same complete prefix',
             sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('VISUAL_RECOVERY_DURATION_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in p['sources'].items())
    old = replay.checked()
    assert old['identity_sha256'] == p['source_plan_sha256'] and old['cases'] == p['cases']
    return p


def one(runtime, env_class, record, archived, initial, condition, prior):
    name, branch, cut = condition
    case = record['case']
    reference = read(case['canonical_start_reference'])
    command = reference['instruction']
    prior_actions = np.load(prior['actions'], allow_pickle=False)
    assert len(prior_actions) == prior['final_step'] - START
    receipt = dict(case=case['case_id'], condition=name, branch_step=branch, cut=cut, reused=False,
                   prior_actions_sha256=prior['actions_sha256'])
    if prior['final_step'] <= cut:
        assert prior['success']
        return dict(receipt, reused=True, success=True, final_step=prior['final_step'], release_checked=False), prior_actions[:0]
    with ExitStack() as stack:
        def create(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            return env, replay.initialize(env, initial)

        plus, raw = create(record['plus_bddl'])
        clean, twin = create(record['clean_bddl'])
        current = replay.observe(raw, command)
        ah = replay.array_hash
        assert reference == dict(image_sha256=ah(current.image), wrist_sha256=ah(current.wrist_image),
                                 proprio_sha256=ah(current.proprio), instruction=command,
                                 post_warmup_simulator_state_sha256=ah(replay.physics(plus)))
        np.testing.assert_array_equal(replay.physics(plus), np.load(record['initial'], allow_pickle=False))
        replay.same_physics(plus, clean)
        for action in archived[:START]:
            raw, twin, done, success = replay.step_pair(plus, clean, action)
            assert not done and not success
        assert ah(replay.physics(plus)) == prior['branch_physics_sha256']
        start_views = (replay.observe(raw, command), replay.observe(twin, command))
        assert {v: [ah(getattr(x, v)) for x in start_views] for v in ('image', 'wrist_image')} == prior['raw_and_reference_rgb']

        prefix = prior_actions[:cut-START]
        for action in prefix:
            raw, twin, done, success = replay.step_pair(plus, clean, action)
            assert not done and not success
        state = ah(replay.physics(plus))
        current, visual_twin = replay.observe(raw, command), replay.observe(twin, command)
        np.testing.assert_array_equal(current.proprio, visual_twin.proprio)
        seed = replay.BASE_SEED + cut // BLOCK
        old_block = replay.predict(runtime, visual_twin, seed)
        matched = min(BLOCK, len(prior_actions) - len(prefix))
        assert matched >= 1
        np.testing.assert_array_equal(old_block[:matched], prior_actions[len(prefix):len(prefix)+matched], err_msg=case['case_id'])

        sent, seeds = [], []
        for index in range(cut, HORIZON):
            if index % BLOCK == 0:
                current = replay.observe(raw, command)
                seed = replay.BASE_SEED + index // BLOCK
                candidate = replay.predict(runtime, current, seed)
                seeds.append(seed)
            action = candidate[index % BLOCK]
            raw, twin, done, success = replay.step_pair(plus, clean, action)
            sent.append(action)
            if done or success:
                break
        assert done or success or index + 1 == HORIZON
        return dict(receipt, final_step=index + 1, success=bool(success), simulator_done=bool(done),
                    release_checked=True, checked_steps=index + 1, release_state_sha256=state,
                    native_prefix_sha256=ah(archived[:START]), recovery_prefix_sha256=ah(prefix),
                    checked_privileged_commands_at_release=matched, release_reference_sha256=ah(old_block[:matched]),
                    first_raw_plan_sha256=ah(np.asarray(sent)[:BLOCK]), actual_video_seeds=seeds), np.asarray(sent)


def run(shard):
    p = checked()

    def probe(runtime, env_class, record, archived, initial, condition):
        return one(runtime, env_class, record, archived, initial, condition, p['archived_rescue'][record['case']['case_id']])

    def assigned(plan, index, pilot):
        assert not pilot and plan['identity_sha256'] == p['identity_sha256']
        return plan['shards'][str(index)]

    with patch.multiple(replay, BASE=BASE, checked=lambda: p, assigned_cases=assigned, one=probe, CONDITIONS=CONDITIONS):
        replay.run(shard)


def audit(jobs):
    p = checked()
    assert len(jobs) == len(p['shards']) == len(set(jobs)) == 4
    results, sources = [], {}
    for index, job in enumerate(jobs):
        state = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True).strip()
        assert state == f'{job}|COMPLETED|0:0'
        source = BASE / f'GPU_{job}/completed.json'
        packet = read(source)
        assert packet['shard'] == index and packet['plan'] == p['identity_sha256']
        assert packet['no_new_model_updates'] and packet['release_checkpoint'] == p['source_checkpoint']['receipt']['sha256']
        assert [(r['case'], r['condition']) for r in packet['rows']] == [(k, n) for k in p['shards'][str(index)] for n, _, _ in CONDITIONS]
        for item in packet['rows']:
            case, cut = item['case'], item['cut']
            prior = p['archived_rescue'][case]
            sent = np.load(item['actions'], allow_pickle=False)
            assert sha(item['actions']) == item['actions_sha256']
            assert (item['condition'], item['branch_step'], cut) in CONDITIONS
            assert item['prior_actions_sha256'] == prior['actions_sha256']
            assert item['reused'] == (prior['final_step'] <= cut)
            if item['reused']:
                assert not item['release_checked'] and item['success'] == prior['success'] and item['final_step'] == prior['final_step']
                assert sent.shape == (0, 7)
            else:
                assert item['release_checked'] and item['checked_steps'] == item['final_step'] and cut < item['final_step'] <= HORIZON
                assert sent.shape == (item['final_step'] - cut, 7) and np.isfinite(sent).all()
                restored = np.load(prior['actions'], allow_pickle=False)
                reference = np.load(p['cases'][case]['actions'], allow_pickle=False)
                count = item['checked_privileged_commands_at_release']
                assert 1 <= count == min(BLOCK, len(restored) - (cut-START))
                assert item['native_prefix_sha256'] == replay.array_hash(reference[:START])
                assert item['recovery_prefix_sha256'] == replay.array_hash(restored[:cut-START])
                assert item['release_reference_sha256'] == replay.array_hash(restored[cut-START:cut-START+count])
                assert item['first_raw_plan_sha256'] == replay.array_hash(sent[:BLOCK])
                assert item['actual_video_seeds'] == [replay.BASE_SEED + i//BLOCK for i in range(cut, item['final_step'], BLOCK)]
            results.append(dict(item, persistent_success=prior['success']))
        sources[str(source)] = sha(source)
    assert len(results) == 48 and len({(r['case'], r['cut']) for r in results}) == 48
    summary = {}
    for cut in CUTOFFS:
        group = [r for r in results if r['cut'] == cut]
        summary[cut] = dict(eligible=len(group), reused=sum(r['reused'] for r in group),
                            successes=sum(r['success'] for r in group),
                            persistent_successes=sum(r['persistent_success'] for r in group),
                            gains=[r['case'] for r in group if r['success'] and not r['persistent_success']],
                            losses=[r['case'] for r in group if not r['success'] and r['persistent_success']])
    target = BASE / 'verified.json'
    assert not target.exists()
    write(target, dict(plan=p['identity_sha256'], direct_policy_scores=0, privileged=True, rows=results, summary=summary, sources=sources))
    print('VISUAL_RECOVERY_DURATION_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('shard', type=int)
    stages.add_parser('audit').add_argument('jobs', nargs=4)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
