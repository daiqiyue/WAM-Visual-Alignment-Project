"""Test a single clean-calibrated exterior landmark correction with the donor fixed."""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import audit, proposal_readback as proposals
from ..camera_geometry_gate.qualify import read, sha, write


HERE = audit.HERE
LOCK = HERE / 'coordinate_trial_lock.json'
DIAGNOSTIC = HERE / 'CPU_7600378/proposal_readback.json'
PANEL_A = audit.WEEK / 'independent_registration/results_all_orders/verified.json'
PANEL_B = audit.WEEK / 'heldout_reporting/order_replication_results/paired.csv'


def freeze():
    from ..heldout_reporting import confirm_execution as confirm
    from ..scene_retrieval_alignment import direct as retrieval
    from ..two_view_layout_guard import score

    plan = audit.checked()
    data = read(DIAGNOSTIC)
    assert data['plus_training_inputs'] == data['new_policy_rollouts'] == 0
    old_a = {r['case']: r['receipts'] for r in read(PANEL_A)['rows'] if r['order'] == 0}
    with PANEL_B.open(newline='') as handle:
        old_b = {r['case']: {a: r[f'{a}_receipt'] for a in ('native', 'router')}
                 for r in csv.DictReader(handle) if r['order'] == '0'}
    threshold = data['frozen_clean_threshold']
    archived = proposals.proposals()
    cases = {}
    files = {DIAGNOSTIC, audit.LOCK, PANEL_A, PANEL_B, proposals.CALIBRATION, Path(__file__),
             HERE / 'COORDINATE_TRIAL.sbatch', HERE / 'coordinate_trial_protocol.md',
             Path(retrieval.__file__), Path(score.__file__), *confirm.shared_sources()}
    for row in data['rows']:
        margin = row['proposal_score']
        if row['category'] != 'Objects Layout' or margin is None or margin <= threshold:
            continue
        cid, panel = row['case'], row['panel']
        assert row['actor'] == 'retrieval'
        entry = archived[panel, cid]
        source = Path(entry['actual_receipt'] if panel == 'A' else entry['source'])
        guard = read(source)
        expected = guard['decision']['geometry']['two_view'] if panel == 'A' else guard['route']['geometry']
        assert expected['score'] == margin and expected['goal'] == row['goal']
        receipts = {a: (old_a if panel == 'A' else old_b)[cid][a] for a in ('native', 'router')}
        refs = {a: read(Path(p)) for a, p in receipts.items()}
        assert refs['native']['first'] == refs['router']['first'] == guard['first']
        assert refs['router']['choice'] == 'retrieval'
        assert all(v['checkpoint'] == read(confirm.LOCK)['checkpoint']['digest'] for v in refs.values())
        files.update((source, *(Path(p) for p in receipts.values())))
        cases[cid] = dict(case=plan['cases'][cid]['case'], panel=panel, expected_proposal=expected,
                          archived=receipts, guard_receipt=str(source))
    assert len(cases) == 2 and {r['panel'] for r in cases.values()} == {'A', 'B'}
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(files)}, cases=cases, threshold=threshold,
                     checkpoint=read(confirm.LOCK)['checkpoint'], newly_planned_rollouts=4,
                     plus_training_inputs=0, optimizer_updates=0, scope='Exposed layout mechanism diagnostic'))
    print('Frozen both above-threshold archived proposals', sorted(cases), flush=True)


def corrected_position(visual, model, proposal):
    index, = [j for j, head in enumerate(model) if head['name'] == proposal['goal'] and not head['fixed']]
    modified = np.array(visual, copy=True)
    modified[index, :2] = proposal['xyz'][:2]
    assert np.array_equal(modified[:, 2], visual[:, 2])
    assert np.array_equal(np.delete(modified, index, axis=0), np.delete(visual, index, axis=0))
    return index, modified


def run():
    from ..heldout_reporting import confirm_execution as confirm
    from ..scene_retrieval_alignment import direct as retrieval
    from ..two_view_layout_guard import score

    plan = confirm.checked(LOCK)
    identity = sha(LOCK)
    out = HERE / f"coordinate_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    by_case = []
    checkpoint = plan['checkpoint']
    posterior, chooser = retrieval.posterior, retrieval.choose
    with confirm.live(checkpoint, out) as (alloc, policy, registration), \
            confirm.renderer.renderer(out / 'renderer', policy.ext.rt.mode) as (process, pipe):
        for cid, item in sorted(plan['cases'].items()):
            case = item['case']
            old = {a: read(Path(path)) for a, path in item['archived'].items()}
            expected = item['expected_proposal']
            canonical = confirm.pre_action(pipe, case, old['router']['first'])
            assert canonical == old['router']['first']
            replay_dir = confirm.condition_directory(out / cid, 'original')
            initial = old['native']['first_packet']
            original = confirm.run_arm(case, canonical, 'original', 'router', initial, policy, registration,
                                       process, pipe, replay_dir, identity, checkpoint['digest'])
            assert original['score'] == old['router']['score'] and original['choice'] == 'retrieval'
            confirm.original.assert_same_trajectory(original, old['router'])
            original_donor = int(policy.selected['e'])
            observed = {}

            def replace(grid, pose, cameras, model):
                assert not observed
                visual, directions = posterior(grid, pose, cameras, model)
                live = score.score(grid, pose, cameras, model)['two_view']
                assert live is not None and live['goal'] == expected['goal'] and live['offset_cm'] == expected['offset_cm']
                np.testing.assert_allclose(live['score'], expected['score'], atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(live['xyz'], expected['xyz'], atol=1e-9, rtol=1e-9)
                assert live['score'] > plan['threshold']
                idx, adjusted = corrected_position(visual, model, live)
                observed.update(visual=visual, adjusted=adjusted, before=visual[idx].tolist(),
                                after=adjusted[idx].tolist(), goal=live['goal'])
                return adjusted, directions

            def choose_same(bank, start, _adjusted):
                return chooser(bank, start, observed['visual'])

            modified_dir = confirm.condition_directory(out / cid, 'wider_grid')
            with patch.object(retrieval, 'posterior', replace), patch.object(retrieval, 'choose', choose_same):
                modified = confirm.run_arm(case, canonical, 'wider_grid', 'router', initial, policy, registration,
                                           process, pipe, modified_dir, identity, checkpoint['digest'])
            assert modified['score'] == original['score'] and modified['choice'] == 'retrieval'
            assert int(policy.selected['e']) == original_donor
            np.testing.assert_array_equal(policy.target, observed['adjusted'])
            a = np.load(replay_dir / 'actions.npy', allow_pickle=False)
            b = np.load(modified_dir / 'actions.npy', allow_pickle=False)
            compare = np.any(a[:min(len(a), len(b))] != b[:min(len(a), len(b))], axis=1)
            changed = np.flatnonzero(compare)
            row = dict(case=cid, panel=item['panel'], old_native_success=old['native']['success'],
                       original_success=original['success'], modified_success=modified['success'],
                       initial_state=canonical['post_warmup_simulator_state_sha256'], donor=original_donor,
                       target=observed['goal'], original_xyz=observed['before'], adjusted_xyz=observed['after'],
                       first_different_executed_action=int(changed[0]) if len(changed) else None,
                       original_receipt=original['receipt'], modified_receipt=modified['receipt'])
            write(out / f'{cid}.json', row)
            by_case.append(row)
            print('Verified same-donor coordinate intervention', cid, row['original_success'], row['modified_success'], flush=True)
    assert len(by_case) == 2
    write(out / 'verified.json', dict(lock=identity, cases=by_case, new_rollouts=4, optimizer_updates=0,
                                      plus_training_inputs=0, gpu_job=alloc['JobId']))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().mode]()
