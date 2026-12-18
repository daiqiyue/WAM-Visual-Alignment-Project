"""Explain the one background outcome lost by three different alignments."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v121_adapter_interpolation import evaluation
from v160_control_change_replay import replay_pairs as engine
from v160_control_change_replay.readback import first_clean_object, milestones


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ALIGN = ROOT / 'alignment'
GRASP = ALIGN / 'v159_carried_region_alignment' / 'development'
WRIST = ALIGN / 'v129_motion_correspondence' / 'development' / 'summary.json'
MOTION = {name: ALIGN / folder / 'development' for name, folder in (
    ('object_motion', 'v168_clean_object_motion_alignment'), ('gated_motion', 'v173_full_motion_alignment'))}


def freeze():
    assert not PLAN.exists()
    grasp_pairs = GRASP / 'plus_prefix120_paired_readback.json'
    reference = [d / 'verified_paired_10k_clean20_plus20.json' for d in MOTION.values()]
    failures = {r['case_id'] for r in engine.read(grasp_pairs)['changed'] if r['direction'] == 'loss'}
    for path in reference:
        p = engine.read(path)
        assert all(sha(f) == h for f, h in p['source_sha256'].items())
        failures &= set(p['metrics']['Background Textures']['losses'])
    target, = failures
    _, protocol = evaluation.checked()
    cases = {s['case_id']: s for s in protocol['cases']}
    case = cases[target]
    assert case['suite'] == 'plus' and case['category'] == 'Background Textures'
    clean = f"clean_t{case['task_index']:02d}_i{case['spec']['init_state_id']:02d}"
    a, b = [engine.read(cases[k]['canonical_start_reference']) for k in (target, clean)]
    assert all(a[x] == b[x] for x in ('proprio_sha256', 'post_warmup_simulator_state_sha256', 'instruction'))
    grasp, wrist = GRASP / 'summary.json', WRIST
    records = {name: [r for r in engine.read(source)['rows'] if r['arm'] == arm] for name, source, arm in (
        ('grasp', grasp, 'aligned'), ('grasp_control', grasp, 'detached'), ('matched_native', wrist, 'matched_native'),
        ('wrist', wrist, 'correspondence'))}
    sources = [Path(__file__), BASE / 'REPLAY_GPU.sbatch', BASE / 'VERIFY_CPU.sbatch',
               grasp_pairs, grasp, wrist, *reference, evaluation.MANIFEST, Path(engine.__file__), Path(engine.meter.__file__)]
    for name, folder in MOTION.items():
        files = [folder / f'verified_shard{i}.json' for i in (0, 1)]
        records[name] = [r for f in files for r in engine.read(f)['rows']]
        sources.extend(files)
    required = {target, clean}
    evidence = {name: {r['case_id']: engine.record(r, cases[r['case_id']], protocol['identity_sha256']) for r in rows
                       if r['case_id'] in required} for name, rows in records.items()}
    for arm, outcomes in evidence.items():
        assert set(outcomes) == required and outcomes[clean]['success']
        assert outcomes[target]['success'] == (arm in {'grasp_control', 'matched_native', 'wrist'})
    p = dict(utc=now(), protocol=protocol['identity_sha256'], paired_clean={target: clean}, records=evidence,
             existing_rollouts_only=True, policy_inference=False, movement_threshold_metres=.02,
             sources={str(f): sha(f) for f in sources})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def summarize():
    audit = BASE / 'verified.json'
    data = engine.read(audit)
    (target, clean), = data['paired_clean'].items()
    assert len(data['results']) == 6 and data['new_scored_rollouts'] == data['training_updates'] == 0
    rows = {}
    for arm, bundle in data['results'].items():
        plain, altered = [bundle['results'][k] for k in (clean, target)]
        observed, shifted = plain['telemetry'], altered['telemetry']
        assert observed['subject_bodies'] == shifted['subject_bodies']
        assert np.array_equal(observed['initial_subject_xyz'], shifted['initial_subject_xyz'])
        first = first_clean_object(observed)
        assert first
        rows[arm] = dict(first_object=first, clean=milestones(plain, first), background=milestones(altered, first),
                         by_subject=shifted['subjects'])
    result = BASE / 'mechanics.json'
    assert not result.exists()
    write(result, dict(utc=now(), case=target, clean=clean, outcomes=rows, source_sha256=sha(audit),
                       scope='one background case chosen because three previously evaluated alignments regressed',
                       new_scored_rollouts=0, training_updates=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    cli.add_argument('--verify')
    args = cli.parse_args()
    if args.freeze:
        freeze()
    else:
        with patch.multiple(engine, BASE=BASE, PLAN=PLAN):
            if args.verify:
                engine.verify(args.verify)
                summarize()
            else:
                engine.run()
