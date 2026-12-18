"""Compare the two sensed approach corrections on a fixed exposed cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting import broad_closed_loop as broad, confirm_execution as base
from ..heldout_reporting import confirmation_headless_adapter as adapter
from . import clean_control, physical, visual
from .live_policy import CONDITIONS, GraspFramePolicy


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'development_lock.json'
RUNS = HERE / 'development_runs'
SHARDS = 4


def freeze(clean_proof, head_dir):
    clean_result = read(clean_proof)
    head = read(head_dir / 'verified.json')
    assert clean_result['lock'] == sha(clean_control.LOCK) and clean_result['plus_training_inputs'] == 0
    assert clean_result['summary']['translation_success'] >= clean_result['summary']['baseline_success']
    assert head['lock'] == sha(visual.LOCK) and head['translation_readout_gate'] and head['no_plus_training_inputs']
    proof, broad_lock = read(broad.RESULTS / 'verified.json'), read(broad.LOCK)
    csv_path = broad.RESULTS / 'paired.csv'
    assert proof['csv_sha256'] == sha(csv_path) and proof['lock'] == sha(broad.LOCK)
    assert proof['scored_rollouts'] == 640 and proof['plus_training_inputs'] == 0
    with csv_path.open(newline='') as file:
        reference_rows = {r['case']: r for r in csv.DictReader(file)}
    misses = set(read(physical.PLAN)['cases'])
    assert len(misses) == 18
    clean_ids = []
    for task in range(10):
        ids = sorted(cid for cid, r in broad_lock['records'].items()
                    if r['case']['task_index'] == task and r['case']['category'] == 'Clean')
        assert len(ids) == 4
        clean_ids.extend(ids[:2])
    sources = {p: sha(p) for p in (Path(__file__), HERE / 'live_policy.py', HERE / 'DEVELOPMENT.sbatch',
               HERE / 'development_protocol.md', Path(base.__file__), Path(adapter.__file__), visual.LOCK,
               clean_control.LOCK, physical.PLAN, broad.LOCK, broad.RESULTS / 'verified.json', csv_path,
               clean_proof, head_dir / 'verified.json', head_dir / 'heads.json')}
    records = {}
    for cid in sorted(misses | set(clean_ids)):
        path = Path(reference_rows[cid]['router_receipt'])
        native = Path(reference_rows[cid]['native_receipt'])
        row, reference = read(path), read(native)
        assert row['execution'] == sha(broad.LOCK) and row['case'] == cid and reference['case'] == cid
        assert row['first'] == reference['first']
        expected_actions = path.with_name('actions.npy')
        assert row['assets']['actions.npy'] == sha(expected_actions)
        if cid in misses:
            assert row['choice'] == 'retrieval' and not row['success']
        sources.update({p: sha(p) for p in (path, native, expected_actions)})
        cell = broad_lock['records'][cid]['case']
        records[cid] = dict(case=cell, original=str(path), first_native=reference['first_packet'])
    case_order = sorted(records)
    write(LOCK, dict(sources={str(p): h for p, h in sources.items()}, arms=list(CONDITIONS), records=records,
                     shards=[case_order[i::SHARDS] for i in range(SHARDS)], checkpoint=broad_lock['checkpoint'],
                     heads=str(head_dir / 'heads.json'), plus_training_inputs=0, formal_scores_before_lock=0,
                     starts_already_exposed=True))


def run(slot):
    lock = base.checked(LOCK)
    identity = sha(LOCK)
    heads = read(Path(lock['heads']))
    assert heads['lock'] == sha(visual.LOCK)
    training = [r for r in visual.clean_rows(read(Path(read(visual.LOCK)['label_proof']))) if r['split'] == 'train']
    out = RUNS / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    failures = []
    completed = []
    with patch.object(base, 'ConfirmationPolicy', GraspFramePolicy):
        with base.live(lock['checkpoint'], out) as (alloc, policy, registration):
            policy.configure(heads, training)
            with ExitStack() as session:
                connection = None
                for cid in lock['shards'][slot]:
                    cell = lock['records'][cid]
                    case, earlier = cell['case'], read(Path(cell['original']))
                    home = out / cid
                    home.mkdir()
                    try:
                        if connection is None:
                            connection = session.enter_context(base.renderer.renderer(
                                out / f'renderer_{len(failures)}', policy.ext.rt.mode))
                        proc, pipe = connection
                        witness = adapter.pre_action(pipe, case, earlier['first'])
                        assert witness == earlier['first']
                        baseline = np.load(Path(cell['original']).with_name('actions.npy'), allow_pickle=False)
                        branches = {}
                        for method in CONDITIONS[1:]:
                            folder = home / method
                            result = base.run_arm(case, witness, method, method, cell['first_native'], policy, registration,
                                                  proc, pipe, folder, identity, lock['checkpoint']['digest'])
                            assert result['first_packet'] == earlier['first_packet'] and result['choice'] == earlier['choice']
                            aperture = policy.grasp_report
                            if aperture is None or not aperture['changed_packets']:
                                assert result['assets']['actions.npy'] == earlier['assets']['actions.npy']
                                assert result['success'] == earlier['success']
                            else:
                                actual = np.load(folder / 'actions.npy', allow_pickle=False)
                                stop = aperture['begin']
                                np.testing.assert_array_equal(actual[:stop], baseline[:stop])
                            branches[method] = dict(retrieval=result['choice'], success=bool(result['success']),
                                                    receipt=result['receipt'], grasp=aperture)
                        write(home / 'completed.json', dict(case=cid, category=case['category'], trial=branches,
                              baseline=bool(earlier['success']), lock=identity))
                        completed.append(cid)
                        print('Verified sensed grasp translation', cid, flush=True)
                    except Exception:
                        failures.append(cid)
                        write(home / 'infrastructure_error.json', dict(case=cid, traceback=traceback.format_exc(), scored=False))
                        session.close()
                        connection = None
    write(out / 'completed.json', dict(lock=identity, job=alloc['JobId'], completed=completed, failures=failures))
    assert not failures, failures


def report():
    lock = base.checked(LOCK)
    cases = sorted(RUNS.glob('GPU_*/**/plus_long_*/completed.json')) + sorted(RUNS.glob('GPU_*/**/clean_*/completed.json'))
    rows = [read(path) for path in cases]
    assert set(lock['records']) == {r['case'] for r in rows} and len(rows) == 38
    assert all(r['lock'] == sha(LOCK) for r in rows)
    summary = {}
    for name, subset in (('clean', [r for r in rows if r['category'] == 'Clean']),
                         ('exposed_ood', [r for r in rows if r['category'] != 'Clean'])):
        counts = {'router': sum(r['baseline'] for r in subset)}
        for method in CONDITIONS[1:]:
            counts[method] = sum(r['trial'][method]['success'] for r in subset)
        summary[name] = counts
    clean, ood = summary['clean'], summary['exposed_ood']
    passed = (
        clean['pinch_visual_xyz'] >= clean['router']
        and ood['pinch_visual_xyz'] >= ood['router'] + 3
        and ood['pinch_visual_xyz'] >= ood['pinch_proprio_xyz'] + 2
    )
    write(HERE / 'development_verified.json', dict(lock=sha(LOCK), rows=rows, counts=summary,
                          new_scored_rollouts=76, independent_rollouts=0, plus_training_inputs=0,
                          independent_test_qualification=passed))
    print('Exposed sensed grasp comparison', summary, 'fresh evaluation gate', passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--clean', type=Path)
    parser.add_argument('--heads', type=Path)
    parser.add_argument('--slot', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.clean.resolve(), args.heads.resolve())
    elif args.mode == 'run':
        run(args.slot)
    else:
        report()
