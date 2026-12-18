"""Measure the fixed-policy coverage ceiling and remaining stages on paired development cases."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PLAN = ROOT / 'plan.json'
V184 = BASE / 'v184_query_free_wrist_policy/development'
V398 = BASE / 'v398_texture_rank_routing'
MECHANICS = BASE / 'v208_query_free_background_mechanics/verified_mechanics.json'
PRIVILEGED = BASE / 'v434_background_gripper_and_rotation/paired_summary.json'
DINO_FILES = dict(v335='v335_spatial_video_gradient_cap/development/paired.json',
                  v338='v338_dinov3_spatial_gradient_cap/development/paired.json')
V393 = BASE / 'v393_camera_seed_contract/verified_full_development_7242065.json'
INTERVENTIONS = {
    'v425_trajectory_switch': ('v425_clean_trajectory_switch/verified_140.json', None, 'texture'),
    'v430_spectrum': ('v430_late_spectrum_routing/verified_140.json', None, 'baseline'),
    'v433_motion': ('v433_motion_readout_development/verified_280.json', 'causal_motion', 'v398'),
    'v433_shifted': ('v433_motion_readout_development/verified_280.json', 'shifted_motion', 'v398'),
    'v436_grasp_handoff': ('v436_grasp_handoff_direct/verified_140.json', None, 'v398'),
}
CATEGORIES = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'Plus')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def exclusive(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def freeze():
    camera_sources = read(V393)['sources']
    assert all(sha(BASE.parent / path) == h for path, h in camera_sources.items())
    sources = [Path(__file__), V184/'summary.json', V184/'verified_paired_10k_clean20_plus120.json',
               V398/'archived_routing_readback.json', V398/'verified_actual_prefix_140.json', V393, MECHANICS, PRIVILEGED,
               *(BASE.parent/path for path in camera_sources), *(BASE/path for path in DINO_FILES.values()),
               *(BASE/path for path, _, _ in INTERVENTIONS.values())]
    exclusive(PLAN, dict(sources={str(p): sha(p) for p in sources},
        question='How much fixed-policy coverage remains with methods from several distinct development experiments?',
        protocol='Only verified identical categories and starting cases, same policy seed, 8-step replanning; where metadata is available, recheck the full start guard.',
        families=['matched native and wrist checkpoints', 'frozen texture router', 'DINO spatial alignments',
                  'corrected attention links', 'late frozen interventions'],
        success_union='Read already executed whole-episode outcomes. Choosing from hindsight is an upper bound for the specified set, not a deployment policy.',
        stage='Use reference-policy v208 physics replay only to describe the intersection of common background failures.',
        plus_fit_inputs=0, optimizer_updates=0, scored_rollouts=0, formal_holdout_accessed=False))


def rows_by(rows, key, count=140):
    out = {r[key]: r for r in rows}
    assert len(out) == len(rows) == count
    return out


def metadata_file(row, expected, success):
    path = Path(row['metadata'])
    raw = path.read_bytes()
    meta = json.loads(raw)
    if 'metadata_sha256' in row:
        assert sha256(raw).hexdigest() == row['metadata_sha256']
    assert meta['status'] == 'completed' and not meta['exceptions']
    assert bool(meta['success']) == bool(success)
    assert meta['case_id'] == expected['case_id'] and meta['task_index'] == expected['task_index']
    assert meta['category'] == expected['category'] and meta['suite'] == expected['suite']
    assert meta['init_state_id'] == expected['init_state_id'] and meta['protocol_sha256'] == expected['protocol_sha256']
    if expected['suite'] == 'clean':
        assert meta['initialization_seed'] == expected['policy_seed'] and meta['replan_steps'] == 8
    else:
        assert meta['policy_seed'] == expected['policy_seed'] and meta['reset_and_all_chunk_seeds_verified']
        with path.with_name('action_trace.jsonl').open() as trace:
            first = json.loads(trace.readline())
        assert first['shape'] == [8, 7] and first['video_seed'] == expected['policy_seed']
    guard_path = path.with_name('canonical_start_guard.json')
    stamp = guard_path.read_bytes()
    guard = json.loads(stamp)
    assert guard['passed']
    return guard['actual'], (str(path), sha256(raw).hexdigest(), str(guard_path), sha256(stamp).hexdigest())


def report(choices, category, baseline='v398'):
    wins = {m: {case for case, succeeded in scored.items() if succeeded} for m, scored in choices.items()}
    united = set.union(*wins.values())
    cases = set(choices[baseline])
    solo = {m: dict(successes=len(w), gain_over_baseline=sorted(w - wins[baseline]),
                  lost_vs_baseline=sorted(wins[baseline] - w)) for m, w in wins.items()}
    k_cover = {}
    for size in (1, 2, 3):
        # All combinations are reported through their maximum and full tie count.
        sizes = [(len(set.union(*(wins[m] for m in c))), c) for c in combinations(wins, size)]
        best = max(k for k, _ in sizes)
        ties = [c for k, c in sizes if k == best]
        k_cover[str(size)] = dict(successes=best, tied_combinations=len(ties), first_example=ties[0])
    return dict(category=category, cases=len(cases), successful_any=len(united), each=solo,
                union_additions=sorted(united - wins[baseline]), failed_all=sorted(cases - united), oracle_k=k_cover)


def stage(row):
    if row['first_move_2cm'] is not None:
        return 'first_object_moved'
    if row['first_bilateral'] is not None:
        return 'bilateral_without_move'
    return 'contact_without_bilateral' if row['first_contact'] is not None else 'no_contact'


def run():
    plan = read(PLAN)
    assert all(sha(Path(f)) == h for f, h in plan['sources'].items())
    pair = read(V184/'verified_paired_10k_clean20_plus120.json')
    expected = rows_by(pair['rows'], 'case_id')
    anchor = rows_by([r for r in read(V184/'summary.json')['rows'] if r['arm'] == 'query_free_wrist_alignment'], 'case_id')
    assert set(anchor) == set(expected) and pair['complete_protocol']
    native = {case: bool(row['candidate']) for case, row in expected.items()}
    assert all(bool(row['success']) == native[case] for case, row in anchor.items())
    archived = rows_by(read(V398/'archived_routing_readback.json')['rows'], 'case')
    texture = rows_by(read(V398/'verified_actual_prefix_140.json')['rows'], 'case')
    assert set(texture) == set(archived) == set(expected)
    assert all(bool(a['v184_success']) == native[k] and bool(texture[k]['native_success']) == native[k] and
               bool(a['archived_routed_success']) == bool(texture[k]['success']) for k, a in archived.items())
    matrix = dict(v184=native, v119={k: bool(a['v119_success']) for k, a in archived.items()},
                  v398={k: bool(a['success']) for k, a in texture.items()})
    guarded = {'v184': anchor}
    for method, file in DINO_FILES.items():
        r = read(BASE/file)
        assert r['clean_training_only'] and r['fixed_development_subset'] and not r['teacher_in_policy']
        guarded[method] = rows_by(r['rows']['current_spatial_edges'], 'case_id')
        matrix[method] = {k: bool(row['success']) for k, row in guarded[method].items()}
        other = rows_by(r['rows']['matched_native'], 'case_id')
        scores = {k: bool(row['success']) for k, row in other.items()}
        if 'v216_native' in matrix:
            assert matrix['v216_native'] == scores
        else:
            matrix['v216_native'], guarded['v216_native'] = scores, other
    cameras = read(V393)
    assert cameras['full_development_complete'] and cameras['protocol'] == pair['protocol']
    for path in cameras['sources']:
        r = read(BASE.parent/path)
        assert r['protocol'] == pair['protocol'] and r['actual_completed'] == 140
        method = 'v393_' + r['candidate']
        camera_rows = rows_by(r['rows'], 'case')
        assert all(bool(row['native_success']) == native[k] for k, row in camera_rows.items())
        matrix[method] = {k: bool(row['success']) for k, row in camera_rows.items()}
    for method, (path, arm, ref) in INTERVENTIONS.items():
        rows = [r for r in read(BASE/path)['rows'] if arm is None or r['arm'] == arm]
        guarded[method] = rows_by(rows, 'case')
        assert all(bool(row[ref]) == matrix['v398'][k] for k, row in guarded[method].items())
        matrix[method] = {k: bool(row['success']) for k, row in guarded[method].items()}
    assert all(set(policy) == set(expected) for policy in matrix.values())
    records = [(m, k, row) for m, data in guarded.items() for k, row in data.items()]

    def check(item):
        method, k, row = item
        guard, files = metadata_file(row, expected[k], matrix[method][k])
        return method, k, guard, files

    with ThreadPoolExecutor(max_workers=8) as workers:
        checked = list(workers.map(check, records))
    anchor_starts = {case: guard for method, case, guard, _ in checked if method == 'v184'}
    assert all(guard == anchor_starts[case] for _, case, guard, _ in checked)
    synopsis = {}
    for cat in CATEGORIES:
        ids = {k for k, r in expected.items() if r['category'] == cat or (cat == 'Plus' and r['category'] != 'Clean')}
        synopsis[cat] = report({m: {k: scored[k] for k in ids} for m, scored in matrix.items()}, cat)
    residual = set(synopsis['Background Textures']['failed_all'])
    mechanism = rows_by(read(MECHANICS)['rows'], 'case', count=40)
    assert all(bool(r['query_free']['background']['success']) == native[k] for k, r in mechanism.items())
    stages = {k: stage(mechanism[k]['query_free']['background']) for k in sorted(residual)}
    privileged = read(PRIVILEGED)
    assert privileged['direct_scores'] == privileged['new_updates'] == 0
    pairs = {k: data for k, data in privileged['pairs'].items() if k in residual}
    assert all(not r['native'] for r in pairs.values())
    outcomes = dict(cases=len(pairs), condition_successes={arm: sum(r[arm] for r in pairs.values()) for arm in privileged['conditions']})
    claims = dict(measured_policy_count=len(matrix), rewitnessed_metadata_count=len(checked), stages=stages,
                  stage_counts=Counter(stages.values()), privileged_intersection=outcomes)
    exclusive(ROOT/'completed.json', dict(plan_sha256=sha(PLAN), claims=claims, synopsis=synopsis, matrix=matrix,
              guard_sources={f: h for _, _, _, (m, mh, g, gh) in checked for f, h in ((m, mh), (g, gh))},
              new_updates=0, scored_rollouts=0))
    for cat, r in synopsis.items():
        print(cat, r['cases'], 'reference', r['each']['v398']['successes'], 'union', r['successful_any'], 'best2', r['oracle_k']['2'])
    print(claims['measured_policy_count'], claims['rewitnessed_metadata_count'], claims['stage_counts'], outcomes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[p.parse_args().stage]()
