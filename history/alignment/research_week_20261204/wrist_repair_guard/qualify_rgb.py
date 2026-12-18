"""Qualify and execute the sealed three-arm Long confirmation."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from .qualify_fresh import OUTPUT, HERE, RECOVERY, proof_path


SELECTION = HERE/'fresh_candidate_selection.json'
EXECUTION = RECOVERY/'fresh_execution.json'
PILOT = RECOVERY/'fresh_policy_pilot.json'
RUNS = RECOVERY/'fresh_confirmation'
SHARDS = 32
ARMS = ('native', 'current_image_guarded_router', 'clean_task_mean_guarded_router')


def selected_cases():
    selection, reservation = read(SELECTION), read(OUTPUT)
    assert all(sha(Path(path)) == expected for path, expected in selection['sources'].items())
    assert selection['sources'][str(OUTPUT)] == sha(OUTPUT)
    assert selection['candidate'] == ARMS[1] and tuple(selection['controls']) == (ARMS[0], ARMS[2])
    assert selection['step_limit'] == 520
    assert selection['policy_steps'] == selection['plus_training_inputs'] == reservation['policy_rollouts'] == 0
    records = {case['case_id']: case for case in reservation['records']}
    assert len(records) == 312 and set(selection['candidate_case_ids']) == records.keys()
    assert all(case['seed'] == 7 for case in records.values())
    return selection, records


def main():
    from ..heldout_reporting import confirm_execution as actor, confirmation_headless_adapter as adapter

    selected, cases = selected_cases()
    physics_path = proof_path()
    physics = read(physics_path)
    assert physics['manifest'] == sha(OUTPUT)
    assert physics['scored_rollouts'] == physics['policy_actions'] == physics['rendered_observations'] == 0
    assert cases.keys() == physics['checks'].keys()
    fixtures = {}
    for case in sorted(cases.values(), key=lambda item: item['case_id']):
        fixtures.setdefault(case['category'], case)
    assert len(fixtures) == 8
    rows = []
    with TemporaryDirectory(dir='/tmp') as folder:
        out = Path(folder)
        with actor.live(selected['checkpoint'], out) as (_, policy, _), \
                actor.renderer.renderer(out/'renderer', policy.ext.rt.mode) as (_, pipe):
            for category, item in sorted(fixtures.items()):
                check = physics['checks'][item['case_id']]
                witness = dict(post_warmup_simulator_state_sha256=check['physics'], robot=check['robot'],
                               noise_code=check['noise'], goal_before_policy=False)
                case = dict(item, CPU_warm_physics_sha256=check['physics'])
                observed = adapter.pre_action(pipe, case, witness)
                assert all(observed[key] == value for key, value in witness.items())
                rows.append(dict(case=case['case_id'], category=category, first=observed))
                print('Fresh renderer reset verified', case['case_id'], category, flush=True)
    write(RECOVERY/f'fresh_rgb_{os.environ["SLURM_JOB_ID"]}.json',
          dict(selection=sha(SELECTION), physics=sha(physics_path), rows=rows,
               policy_actions=0, scored_rollouts=0, plus_training_inputs=0))


def freeze():
    from ..later_grasp_gate import direct as later
    from ..preclosure_reobserve.development import LOCK as DEVELOPMENT

    selected, cases = selected_cases()
    development = read(DEVELOPMENT)
    assert development['checkpoint'] == selected['checkpoint']
    pilots = {}
    sources = [Path(__file__), SELECTION, OUTPUT, DEVELOPMENT, HERE/'QUALIFY_RGB.sbatch',
               later.CALIBRATION, later.shadow.LOCK, later.first.FIT,
               later.first.DETECTOR, later.first.QUALIFIED]
    for category, expected in (('Clean', 'native'), ('Camera Viewpoints', 'retrieval')):
        cid = min(cid for cid, record in development['cases'].items()
                  if record['category'] == category and record['choice'] == expected)
        item = development['cases'][cid]
        assert cid not in cases
        pilots[cid] = item
        for key in ('reference', 'native'):
            path = Path(item[key])
            assert sha(path) == development['sources'][str(path)]
            sources.append(path)
    slots = [[] for _ in range(SHARDS)]
    order = sorted(cases, key=lambda cid: (cases[cid]['category'], cases[cid]['task_index'], cid))
    for index, cid in enumerate(order):
        slots[index % SHARDS].append(cid)
    assert set().union(*map(set, slots)) == cases.keys()
    write(EXECUTION, dict(selection=sha(SELECTION), sources={str(path): sha(path) for path in sources},
                          slots=slots, pilots=pilots, plus_training_inputs=0))
    print('Frozen execution', sha(EXECUTION), len(cases), len(slots), flush=True)


def verified_execution():
    selected, cases = selected_cases()
    plan = read(EXECUTION)
    assert plan['selection'] == sha(SELECTION) and plan['plus_training_inputs'] == 0
    assert all(sha(Path(path)) == expected for path, expected in plan['sources'].items())
    assert len(plan['slots']) == SHARDS and sum(map(len, plan['slots'])) == len(cases)
    assert set().union(*map(set, plan['slots'])) == cases.keys()
    return selected, cases, plan


def guard_inputs():
    from ..later_grasp_gate import direct as later

    bank, _, _ = later.read_bank()
    calibration = read(later.CALIBRATION)
    allowed = read(later.shadow.LOCK)['qualified_clean_tasks']
    floors = {t: calibration['floors'][str(t)] for t in allowed}
    attempts = defaultdict(dict)
    for row in calibration['attempts']:
        attempts[row['task']][row['episode']] = row
    return bank, floors, attempts


def execute(actor, pipe, process, policy, registration, case, start, root, arm, checkpoint, inputs, native=None):
    from ..heldout_reporting.mean_layout_control import task_mean
    from ..later_grasp_gate import direct as later
    from ..scene_retrieval_alignment import direct as retrieval

    dest = actor.condition_directory(root, arm)
    probe, observed = {}, {}
    guard = None
    with ExitStack() as changes:
        if arm == ARMS[0]:
            original_action = policy.action

            def native_with_first_frame_decision(current, seed):
                if not policy.calls:
                    assert not probe
                    with patch.object(policy, 'condition', 'router'):
                        probe.update(policy.route(current))
                return original_action(current, seed)

            changes.enter_context(patch.object(policy, 'action', native_with_first_frame_decision))
        else:
            guard = later.LaterGuard(policy, actor.renderer.old.Policy.action, *inputs)
            changes.enter_context(patch.object(policy, 'action', guard))
            if arm == ARMS[2]:
                changes.enter_context(patch.object(retrieval, 'posterior', task_mean(retrieval.posterior, observed)))
        method = 'native' if arm == ARMS[0] else 'router'
        record = actor.run_arm(case, start, arm, method, None if native is None else native['first_packet'],
                               policy, registration, process, pipe, dest, sha(EXECUTION), checkpoint)
    assert record['first'] == start
    if arm == ARMS[0]:
        assert record['choice'] == 'native' and probe['actor'] in ('native', 'retrieval')
    else:
        expected = native['probe']
        assert record['route'] == expected and record['choice'] == expected['actor']
        assert bool(observed) == (arm == ARMS[2] and record['choice'] == 'retrieval')
    info = dict(arm=arm, case=case['case_id'], identity=sha(EXECUTION), probe=probe or None,
                donor=int(policy.selected['e']) if record['choice'] == 'retrieval' else None,
                early=None if guard is None else guard.early.switch,
                later=None if guard is None else guard.switch,
                record_sha256=sha(dest/'verified.json'))
    return record, info, dest


def pilot():
    from ..heldout_reporting import confirm_execution as actor

    selected, _, plan = verified_execution()
    inputs = guard_inputs()
    proof = []
    with TemporaryDirectory(dir='/tmp') as temporary:
        root = Path(temporary)
        with actor.live(selected['checkpoint'], root) as (_, policy, registration), \
                actor.renderer.renderer(root/'renderer', policy.ext.rt.mode) as (process, pipe):
            for cid, item in sorted(plan['pilots'].items()):
                case = item['case']
                original = read(Path(item['reference']))
                native_before = read(Path(item['native']))
                assert original['first'] == native_before['first']
                start = actor.pre_action(pipe, case, original['first'])
                common = (actor, pipe, process, policy, registration, case, start, root/cid)
                digest = selected['checkpoint']['digest']
                native, meta, _ = execute(*common, ARMS[0], digest, inputs)
                assert native['assets']['actions.npy'] == native_before['assets']['actions.npy']
                assert native['success'] == native_before['success']
                native['probe'] = meta['probe']
                actors = []
                for arm in ARMS[1:]:
                    result, info, _ = execute(*common, arm, digest, inputs, native)
                    assert result['choice'] == item['choice']
                    if arm == ARMS[1]:
                        assert result['assets']['actions.npy'] == original['assets']['actions.npy']
                        assert result['success'] == original['success']
                    if item['choice'] == 'native':
                        assert result['assets']['actions.npy'] == native['assets']['actions.npy']
                        assert result['success'] == native['success']
                    actors.append(dict(arm=arm, record=info, actions=result['assets']['actions.npy']))
                proof.append(dict(case=cid, first=start, actor=item['choice'],
                                  native_actions=native['assets']['actions.npy'], arms=actors))
                print('Exposed integration case accepted', cid, item['choice'], flush=True)
    write(PILOT, dict(execution=sha(EXECUTION), rows=proof, fresh_policy_steps=0, plus_training_inputs=0))


def rgb_witnesses(cases):
    physical_path = proof_path()
    physical = read(physical_path)
    assert physical['manifest'] == sha(OUTPUT) and physical['checks'].keys() == cases.keys()
    assert physical['scored_rollouts'] == physical['policy_actions'] == physical['rendered_observations'] == 0
    rgb, = (read(path) for path in RECOVERY.glob('fresh_rgb_*.json')
            if read(path)['physics'] == sha(physical_path) and read(path)['selection'] == sha(SELECTION))
    assert rgb['scored_rollouts'] == rgb['policy_actions'] == rgb['plus_training_inputs'] == 0
    observed = {record['case']: record['first'] for record in rgb['rows']}
    assert len(observed) == 8 and observed.keys() <= cases.keys()
    assert {cases[cid]['category'] for cid in observed} == {case['category'] for case in cases.values()}
    witnesses = {}
    for cid, values in physical['checks'].items():
        witnesses[cid] = dict(post_warmup_simulator_state_sha256=values['physics'], robot=values['robot'],
                              noise_code=values['noise'], goal_before_policy=False)
        if cid in observed:
            assert all(observed[cid][k] == v for k,v in witnesses[cid].items())
            witnesses[cid] = observed[cid]
    return witnesses


def require_pilot():
    proof = read(PILOT)
    assert proof['execution'] == sha(EXECUTION)
    assert proof['fresh_policy_steps'] == proof['plus_training_inputs'] == 0
    assert {r['actor'] for r in proof['rows']} == {'native', 'retrieval'}
    for row in proof['rows']:
        if row['actor'] == 'native':
            assert all(arm['actions'] == row['native_actions'] for arm in row['arms'])


def package_path(cid, arm):
    return RUNS/cid/f'{arm}.zip'


def preserve_package(cid, arm, info, dest, record):
    target = package_path(cid, arm)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix='.pending-', delete=False) as temporary:
        try:
            with ZipFile(temporary, 'w', ZIP_DEFLATED) as bundle:
                for name in (*record['assets'], 'verified.json'):
                    bundle.write(dest/name, name)
                bundle.writestr('arm.json', json.dumps(info))
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, target)
        finally:
            os.unlink(temporary.name)


def load_package(cid, arm, case, checkpoint, witness):
    target = package_path(cid, arm)
    if not target.is_file():
        return None
    with ZipFile(target) as bundle:
        info = json.loads(bundle.read('arm.json'))
        verified = bundle.read('verified.json')
        assert info['case'] == cid and info['arm'] == arm and info['identity'] == sha(EXECUTION)
        assert hashlib.sha256(verified).hexdigest() == info['record_sha256']
        record = json.loads(verified)
        assert record['condition'] == arm and record['checkpoint'] == checkpoint
        assert record['execution'] == info['identity'] and record['case'] == cid
        assert all(record['first'][key] == value for key,value in witness.items())
        assert 1 <= record['steps'] <= 520 and type(record['success']) is bool
        expected_reason = 'simulator_success' if record['success'] else 'simulator_done'
        assert record['reason'] == expected_reason or (
            not record['success'] and record['reason'] == '520_step_limit' and record['steps'] == 520)
        assert set(bundle.namelist()) == {'arm.json','verified.json',*record['assets']}
        assert all(hashlib.sha256(bundle.read(asset)).hexdigest() == hash_value
                   for asset, hash_value in record['assets'].items())
        reset = json.loads(bundle.read('raw_initial_state_guard.json'))
        assert reset['float64_sha256'] == case['raw_float64_sha256'] and reset['passed']
    return dict(record, probe=info['probe'], donor=info['donor'],
                switches=[info['early'],info['later']], package=str(target))


def case_receipts(cid, case, checkpoint, witness):
    records = {arm: result for arm in ARMS if (result := load_package(cid, arm, case, checkpoint, witness))}
    if not records:
        return records
    native = records['native']
    assert native['choice'] == 'native' and native['probe']['actor'] in ('native','retrieval')
    for arm in ARMS[1:]:
        if arm in records:
            assert records[arm]['first'] == native['first'] and records[arm]['route'] == native['probe']
    return records


def complete(records):
    return bool(records) and (records['native']['probe']['actor'] == 'native' or set(records) == set(ARMS))


def score(slot):
    from ..heldout_reporting import confirm_execution as actor, confirmation_headless_adapter as adapter

    selected, cases, plan = verified_execution()
    require_pilot()
    witnesses = rgb_witnesses(cases)
    assert 0 <= slot < SHARDS
    checkpoint = selected['checkpoint']['digest']
    RUNS.mkdir(parents=True, exist_ok=True)
    inputs = guard_inputs()
    failed = []
    with (RUNS/f'slot_{slot}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending = []
        for cid in plan['slots'][slot]:
            accepted = case_receipts(cid,cases[cid],checkpoint,witnesses[cid])
            if not complete(accepted):
                pending.append((cid, accepted))
        if not pending:
            print('All trial receipts already verified for slot', slot, flush=True)
            return
        with TemporaryDirectory(dir='/tmp') as temporary:
            root = Path(temporary)
            with actor.live(selected['checkpoint'], root) as (_, policy, registration), ExitStack() as rendered:
                renderer = None
                for cid, records in pending:
                    witness = records['native']['first'] if records else witnesses[cid]
                    case = dict(cases[cid], CPU_warm_physics_sha256=witness['post_warmup_simulator_state_sha256'])
                    try:
                        if renderer is None:
                            renderer = rendered.enter_context(actor.renderer.renderer(
                                root/f'renderer_{len(failed)}', policy.ext.rt.mode))
                        process, pipe = renderer
                        start = adapter.pre_action(pipe, case, witness)
                        for arm in ARMS:
                            if arm in records:
                                continue
                            native = records.get('native')
                            if native and native['probe']['actor'] == 'native':
                                break
                            result, info, dest = execute(actor,pipe,process,policy,registration,case,start,root/cid,
                                                          arm,checkpoint,inputs,native)
                            preserve_package(cid,arm,info,dest,result)
                            records[arm] = dict(result, probe=info['probe'])
                        assert complete(case_receipts(cid,case,checkpoint,witness))
                        print('Sealed case evidence verified', cid, flush=True)
                    except Exception:
                        import traceback

                        failed.append(cid)
                        traceback.print_exc()
                        rendered.close()
                        renderer = None
        assert not failed, ('Incomplete infrastructure cases', failed)


def summarize(rows, arm, reference, rng):
    subject = np.array([sum(row['results'][arm] for row in rows if row['task'] == t) for t in range(10)])
    comparator = np.array([sum(row['results'][reference] for row in rows if row['task'] == t) for t in range(10)])
    sizes = np.array([sum(row['task'] == t for row in rows) for t in range(10)])
    draws = rng.integers(0,10,(20000,10))
    denominator = sizes[draws].sum(1)
    samples = 100*(subject-comparator)[draws].sum(1)[denominator>0]/denominator[denominator>0]
    wins = [row['case'] for row in rows if row['results'][arm] and not row['results'][reference]]
    losses = [row['case'] for row in rows if row['results'][reference] and not row['results'][arm]]
    return dict(n=len(rows), candidate=int(subject.sum()), reference=int(comparator.sum()),
                wins=wins, losses=losses, delta_pp=100*(len(wins)-len(losses))/len(rows),
                descriptive_task_95pp=np.quantile(samples,(.025,.975)).tolist())


def report():
    selected, cases, _ = verified_execution()
    witnesses = rgb_witnesses(cases)
    require_pilot()
    checkpoint = selected['checkpoint']['digest']
    rows = []
    for cid, case in sorted(cases.items()):
        records = case_receipts(cid,case,checkpoint,witnesses[cid])
        assert complete(records), cid
        results = {arm: records.get(arm,records['native'])['success'] for arm in ARMS}
        rows.append(dict(case=cid, task=case['task_index'], category=case['category'], results=results,
                         donors={a: r['donor'] for a,r in records.items()},
                         guard_switches={a: r['switches'] for a,r in records.items()},
                         archive_sources={a:r['package'] for a,r in records.items()},
                         native_reused=len(records)==1))
    groups = {c: [r for r in rows if r['category'] == c] for c in {r['category'] for r in rows}}
    groups['Primary six OOD categories'] = [r for r in rows if r['category'] not in ('Clean','Objects Layout')]
    groups['Five visual and physical categories'] = [
        r for r in groups['Primary six OOD categories'] if r['category'] != 'Language Instructions']
    groups['Full reserved OOD'] = [r for r in rows if r['category'] != 'Clean']
    assert {k:len(groups[k]) for k in ('Clean','Objects Layout','Primary six OOD categories',
                                       'Five visual and physical categories','Full reserved OOD')} == {
        'Clean':40,'Objects Layout':32,'Primary six OOD categories':240,
        'Five visual and physical categories':200,'Full reserved OOD':272}
    summaries = {}
    for label, group in sorted(groups.items()):
        rng = np.random.default_rng(61207)
        summaries[label] = dict(native=summarize(group,ARMS[1],ARMS[0],rng),
                                mean=summarize(group,ARMS[1],ARMS[2],rng))
    primary = summaries['Primary six OOD categories']['native']
    clean = summaries['Clean']['native']
    gap = 100*(clean['candidate']/clean['n']-primary['candidate']/primary['n'])
    criteria = dict(gain=primary['delta_pp'] >= 10, gap=gap <= 10, clean=clean['delta_pp'] >= -5)
    write(RECOVERY/'fresh_three_arm_results.json', dict(execution=sha(EXECUTION), cases=rows, categories=summaries,
          clean_ood_gap_pp=gap, targets=criteria, policy_results=len(rows)*3,
          actual_rollouts=sum(len(row['archive_sources']) for row in rows), plus_training_inputs=0))
    with (RECOVERY/'fresh_three_arm_cases.csv').open('x',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('case','official_task','category',*ARMS,'native_reused'))
        for row in rows:
            writer.writerow((row['case'],row['task'],row['category'],*[int(row['results'][a]) for a in ARMS],
                             int(row['native_reused'])))
    print('Sealed report complete', len(rows), 'primary OOD gap', gap, 'criteria', criteria, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('rgb','freeze','pilot','score','report'), nargs='?', default='rgb')
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'score':
        score(args.slot)
    else:
        {'rgb': main, 'freeze': freeze, 'pilot': pilot, 'report': report}[args.mode]()
