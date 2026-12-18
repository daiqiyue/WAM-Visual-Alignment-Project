"""Compose the existing clean visual repair and guarded router on fixed development starts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from ..camera_geometry_gate import landmark_repair as repair
from ..camera_geometry_gate.landmark_repair_camera import deployed
from ..camera_geometry_gate.qualify import read, sha, write
from ..later_grasp_gate import direct as later
from ..preclosure_reobserve import development as original


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'development_lock.json'
CALIBRATION = repair.HERE / 'repair_GPU_7597146/calibration.json'
WRIST = repair.WRIST / 'models.json'
SHARDS = original.SHARDS
ASSETS = ('actions.npy', 'initial_sim_state.npy', 'verified.json')


def freeze():
    broad = original.checked()
    prior = read(original.HERE / 'development_verified.json')
    proof = CALIBRATION.with_name('verified.json')
    fit = read(proof)
    assert prior['lock'] == sha(original.LOCK) and prior['direct'] == 442 and len(prior['rows']) == 320
    assert broad['plus_training_inputs'] == prior['plus_training_inputs'] == fit['plus_inputs'] == 0
    assert fit['train'] == 308 and fit['validation'] == 70 and fit['screen_passed']
    assert fit['lock'] == sha(repair.LOCK) and fit['calibration'] == sha(CALIBRATION)
    width_fit = WRIST.with_name('verified.json')
    wrist = read(width_fit)
    assert wrist['selected_width'] == 64 and wrist['plus_inputs'] == 0
    assert wrist['sources'][str(WRIST)] == sha(WRIST)
    specimens = broad['cases']
    assert len(specimens) == 320
    retrieval = {cid for cid, r in specimens.items() if r['choice'] == 'retrieval'}
    assert len(retrieval) == 221
    clean, camera = (min(cid for cid in retrieval if specimens[cid]['category'] == category)
                     for category in ('Clean', 'Camera Viewpoints'))
    groups = [[clean, camera]]
    for group in broad['groups'][1:]:
        groups.append([cid for cid in group if cid not in groups[0]])
    groups[1].extend(cid for cid in broad['groups'][0] if cid not in groups[0])
    assert len(groups) == SHARDS+1 and sum(map(len, groups)) == len(retrieval)
    assert set().union(*map(set, groups)) == retrieval
    files = [Path(__file__), HERE/'protocol.md', HERE/'GPU.sbatch', HERE/'CPU.sbatch',
             original.LOCK, original.HERE/'development_verified.json', original.PARENT,
             CALIBRATION, proof, repair.LOCK, WRIST, width_fit, Path(repair.__file__),
             repair.HERE/'landmark_repair_camera.py', Path(later.__file__), Path(later.first.__file__),
             later.CALIBRATION, later.shadow.LOCK, later.first.FIT, later.first.DETECTOR,
             later.first.QUALIFIED]
    write(LOCK, dict(sources={str(path): sha(path) for path in files}, groups=groups,
                     checkpoint=broad['checkpoint'], plus_training_inputs=0, step_limit=520,
                     direct=221, native_reuse=99, former_panel_exposed=True))
    print('Locked wrist-repair plus guarded retrieval', sha(LOCK), groups[0], flush=True)


def checked():
    plan = read(LOCK)
    assert plan['plus_training_inputs'] == 0 and plan['direct'] == 221 and plan['step_limit'] == 520
    assert all(sha(Path(path)) == expected for path, expected in plan['sources'].items())
    baseline = read(original.LOCK)
    assert baseline['checkpoint'] == plan['checkpoint']
    return plan, baseline


def trials(paths):
    evidence = {}
    identity = sha(LOCK)
    for path in sorted(paths):
        with ZipFile(path) as archive:
            for entry in archive.namelist():
                if not entry.endswith('/comparison.json'):
                    continue
                row = json.loads(archive.read(entry))
                assert row['lock'] == identity and row['case'] not in evidence
                prefix = entry.rsplit('/', 1)[0]
                for name in ASSETS:
                    assert hashlib.sha256(archive.read(f'{prefix}/{name}')).hexdigest() == row['assets'][name]
                evidence[row['case']] = dict(row, archive=str(path), entry=entry)
    return evidence


def run_trial(actor, policy, registration, process, pipe, case, start, native_packet, checkpoint, root,
              bank, floors, attempts, repair_inputs=()):
    guard = later.LaterGuard(policy, actor.renderer.old.Policy.action, bank, floors, attempts)
    result_dir = actor.condition_directory(root, 'wrist_repair' if repair_inputs else 'matched')
    with patch.object(policy, 'action', guard):
        if repair_inputs:
            with deployed(policy, *repair_inputs):
                result = actor.run_arm(case, start, 'wrist_repair', 'router', native_packet, policy,
                                       registration, process, pipe, result_dir, sha(LOCK), checkpoint)
        else:
            result = actor.run_arm(case, start, 'matched', 'router', native_packet, policy,
                                   registration, process, pipe, result_dir, sha(LOCK), checkpoint)
    assert result['choice'] == 'retrieval' and result['first'] == start
    assert policy.selected is not None
    return result, result_dir, policy.selected['e'], guard.early.switch, guard.switch


def run(slot, recover):
    from ..heldout_reporting import confirm_execution as actor

    plan, baseline = checked()
    # Every production group runs after the exclusive smoke job accepts both fixtures.
    if slot:
        smoke, = (read(path) for path in HERE.glob('GPU_*/completed.json') if read(path)['slot'] == 0)
        assert smoke['lock'] == sha(LOCK) and smoke['cases'] == plan['groups'][0] and smoke['matched_exact']
    bank, _, _ = later.read_bank()
    calib = read(later.CALIBRATION)
    floors = {t: calib['floors'][str(t)] for t in read(later.shadow.LOCK)['qualified_clean_tasks']}
    attempts = defaultdict(dict)
    for row in calib['attempts']:
        attempts[row['task']][row['episode']] = row
    heads, fit, settings = (read(path) for path in (WRIST, CALIBRATION, repair.LOCK))
    assert not any(read(path)['slot'] == slot for path in HERE.glob('GPU_*/completed.json'))
    recovered = trials([HERE / f'GPU_{job}' / 'actions.zip' for job in recover])
    assert recovered.keys() <= set(plan['groups'][slot])
    target = HERE / f'GPU_{os.environ["SLURM_JOB_ID"]}'
    target.mkdir()
    matched_exact = False
    with TemporaryDirectory(dir=os.environ.get('SLURM_TMPDIR')) as workspace:
        root = Path(workspace)
        with actor.live(plan['checkpoint'], root) as (_, policy, registration), \
                actor.renderer.renderer(root/'renderer', policy.ext.rt.mode) as (process, pipe):
            for cid in plan['groups'][slot]:
                if cid in recovered and (slot or matched_exact):
                    continue
                item = baseline['cases'][cid]
                case = item['case']
                reference, native = Path(item['reference']), Path(item['native'])
                assert all(sha(path) == baseline['sources'][str(path)] for path in (reference, native))
                old, first_native = read(reference), read(native)
                assert old['first'] == first_native['first'] and old['success'] == item['success']
                start = actor.pre_action(pipe, case, old['first'])
                gold = reference.with_name('actions.npy')
                assert sha(gold) == old['assets']['actions.npy']
                checkpoint = plan['checkpoint']['digest']
                common = (actor, policy, registration, process, pipe, case, start, first_native['first_packet'],
                          checkpoint, root/cid, bank, floors, attempts)
                if slot == 0 and not matched_exact:
                    control, _, _, _, _ = run_trial(*common)
                    assert control['success'] == item['success']
                    assert control['assets']['actions.npy'] == old['assets']['actions.npy']
                    matched_exact = True
                    if cid in recovered:
                        continue
                diagnostic = {}
                result, output, donor, early, late = run_trial(*common, (heads, fit, settings, diagnostic))
                assert isinstance(diagnostic.get('altered'), list)
                changed = bool(diagnostic['altered'])
                if not changed:
                    assert result['success'] == item['success']
                    assert result['assets']['actions.npy'] == old['assets']['actions.npy']
                arrays = {name: sha(output/name) for name in ASSETS}
                assert all(result['assets'][name] == arrays[name] for name in ASSETS[:2])
                row = dict(lock=sha(LOCK), case=cid, success=result['success'], baseline=item['success'],
                           donor=int(donor), early_switch=early, later_switch=late, repair=diagnostic,
                           assets=arrays, reason=result['reason'])
                with ZipFile(target/'actions.zip', 'a', ZIP_DEFLATED) as archive:
                    for name in ASSETS:
                        archive.write(output/name, f'{cid}/{name}')
                    archive.writestr(f'{cid}/comparison.json', json.dumps(row))
                print('Wrist repair and guarded retrieval', cid, len(diagnostic['altered']),
                      early, late, item['success'], result['success'], flush=True)
    write(target/'completed.json', dict(lock=sha(LOCK), slot=slot, matched_exact=matched_exact,
                                       cases=plan['groups'][slot]))


def report():
    plan, baseline = checked()
    scores = trials(HERE.glob('GPU_*/actions.zip'))
    assert scores.keys() == {cid for group in plan['groups'] for cid in group}
    categories = defaultdict(Counter)
    rows = []
    for cid, item in baseline['cases'].items():
        row = scores.get(cid)
        before = item['success']
        assert row is not None or item['choice'] == 'native'
        after = row['success'] if row is not None else before
        categories[item['category']].update(n=1, reference=before, candidate=after,
                                           gains=after and not before, losses=before and not after,
                                           altered=row is not None and bool(row['repair']['altered']))
        rows.append(dict(case=cid, category=item['category'], task=item['case']['task_index'],
                         before=before, after=after, source=row))
    ood = sum((counts for key, counts in categories.items() if key != 'Clean'), Counter())
    clean, camera = (categories[key] for key in ('Clean', 'Camera Viewpoints'))
    qualifies = ood['gains']-ood['losses'] >= 3 and clean['candidate'] >= clean['reference']
    qualifies = qualifies and camera['candidate'] >= camera['reference']
    write(HERE/'development_verified.json',
          dict(lock=sha(LOCK), rows=rows, categories=categories, ood=ood, direct=len(scores),
               qualifies_for_fresh_confirmation=qualifies, plus_training_inputs=0))
    print('Composed candidate OOD', dict(ood), 'Clean', dict(clean), 'Advance', qualifies, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('slot', type=int, nargs='?')
    parser.add_argument('--recover', type=int, nargs='*', default=[])
    ns = parser.parse_args()
    if ns.mode == 'run':
        run(ns.slot, ns.recover)
    else:
        {'freeze': freeze, 'report': report}[ns.mode]()
