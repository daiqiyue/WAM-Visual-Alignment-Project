"""Recheck renderer receipts and look for previous policy exposure without reading scores into the output."""
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = Path('/path/to/shared/assets/cosmos_visual_alignment')
EXPANDED = ROOT / 'alignment/expanded_plus'
EXPOSURE = ROOT / 'alignment/evaluation_exposure'
SKIP = {'.git', '.codex', '.aws', '.agents', '__pycache__', 'vendor', 'node_modules',
        'envs', 'env_overlay', 'CAI_Assignment_2'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_receipts():
    plan = read(EXPANDED / 'protocol.json')
    lock = read(HERE / 'research_manifest.json')['previously_locked_extended_candidate_pool']
    assert plan['candidate_sha256'] == sha(lock['path']) == lock['sha256']
    assert plan['physics_sha256'] == sha(EXPOSURE / 'heldout_full_physics_summary.json')
    aggregate = read(EXPANDED / 'readiness_proven.json')
    assert aggregate['protocol_sha256'] == plan['identity_sha256']
    cases = {r['case_id']: r for r in plan['cases']}
    verified = set()
    for source, expected in aggregate['sources'].items():
        assert sha(source) == expected
        shard = read(source)
        assert shard['protocol_sha256'] == plan['identity_sha256']
        assert shard['policy_actions'] == 0 and not shard['loaded_policy']
        for r in shard['cases']:
            key = r['case_id']
            assert key not in verified and r['status'] == 'passed'
            assert r['first'] == r['repeated'] == aggregate['rows'][key]['first']
            assert r['first']['post_warmup_simulator_state_sha256'] == cases[key]['CPU_warm_physics_sha256']
            assert r['raw_float64_sha256'] == cases[key]['raw_float64_sha256']
            assert not r['first']['goal_before_policy']
            assert all(len(r['first'][f]) == 64 for f in ('image_sha256', 'wrist_sha256', 'proprio_sha256'))
            verified.add(key)
    assert len(verified) == 160 and verified == cases.keys()
    assert all(n == 20 for n in Counter(r['category'] for r in cases.values()).values())
    transport = read(EXPANDED / 'actor_transport/7187107/status.json')
    assert transport['new_scored_rollouts'] == 0 and not transport['uses_heldout_cases']
    assert set(transport['fixed_fixture_ids']).isdisjoint(r.get('official_id') for r in cases.values())
    drift = [k for k, v in plan['source_hashes'].items() if not Path(k).is_file() or sha(k) != v]
    return cases, {'protocol': sha(EXPANDED / 'protocol.json'), 'candidate': lock['sha256'],
                   'aggregate': sha(EXPANDED / 'readiness_proven.json'), 'raw_shards': aggregate['sources'],
                   'actor_transport': sha(EXPANDED / 'actor_transport/7187107/status.json'),
                   'renderer_cases': len(verified), 'noncandidate_actor_fixtures': len(transport['fixed_fixture_ids']),
                   'current_source_drift_from_renderer_lock': drift}


def main():
    out = HERE / ('exposure_CPU_' + os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=False)
    cases, evidence = verify_receipts()
    by_env = defaultdict(dict)
    by_official = {}
    task_names = {}
    for key,r in cases.items():
        name = r.get('name', r['task'])
        by_env[name][r['init_state_id']] = key
        if 'official_id' in r:
            by_official[r['official_id']] = name
        task_names[r['task_index']] = r['task']
    counts, env_counts, exact, unknown, possible = Counter(), Counter(), Counter(), Counter(), Counter()
    errors = []
    def error(exc):
        errors.append(str(exc))
    def record(writer, path, name, init, digest):
        env_counts[name] += 1
        if name in by_env:
            key = by_env[name].get(init)
            if key:
                exact[key] += 1
            elif init is None:
                unknown[name] += 1
        writer.writerow([path, digest, name, init])
    with gzip.open(out / 'scored_sources.csv.gz', 'wt', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source', 'source_sha256', 'environment', 'init_state_id'])
        for root in (SHARED, ROOT):
            for folder, dirs, files in os.walk(root, onerror=error, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in SKIP)
                if 'metadata.json' not in files:
                    continue
                path = Path(folder, 'metadata.json')
                counts['metadata_files'] += 1
                try:
                    raw = path.read_bytes()
                    r = json.loads(raw)
                except (OSError, ValueError) as exc:
                    error(f'{path}: {exc}')
                    continue
                if not isinstance(r, dict) or 'success' not in r:
                    counts['without_trial_success_field'] += 1
                    continue
                # Retain ambiguous trials as a separate unresolved exposure, independent of outcome.
                name = r.get('name')
                if name is None and str(r.get('category') or r.get('suite')).lower() in ('clean','libero_10'):
                    name = r.get('base_task_name') or task_names.get(r.get('task_index', r.get('task_id')))
                if name is None and r.get('id') in by_official:
                    name = by_official[r['id']]
                init = r.get('init_state_id')
                if isinstance(init, str) and init.isdecimal():
                    init = int(init)
                if not isinstance(init,int):
                    init = None
                if (r.get('status') != 'completed' or type(r['success']) not in (bool,int)
                        or not isinstance(r.get('steps'),int) or r['steps'] <= 0):
                    counts['other_trial_status_or_schema'] += 1
                    if name in by_env and (init is None or init in by_env[name]):
                        possible[str(path)] += 1
                    continue
                counts['completed_scored_metadata'] += 1
                if not name:
                    counts['completed_without_resolvable_name'] += 1
                record(writer, path, name, init, hashlib.sha256(raw).hexdigest())
        formal_path = ROOT / 'formal_by_case_v3.csv'
        formal_plan = read(ROOT / 'final_protocol_v3.json')
        plus = {str(r['id']): r for r in formal_plan['plus']}
        formal_sha = sha(formal_path)
        with formal_path.open(newline='') as stream2:
            for n,r in enumerate(csv.DictReader(stream2),2):
                assert r['success'] in ('1','0') and int(r['steps']) > 0
                if r['split'] == 'plus':
                    row = plus[r['variant']]
                    name, init = row['name'], row['init_state_id']
                else:
                    assert r['variant'].startswith('init')
                    name, init = r['base_task_name'], int(r['variant'][4:])
                record(writer, f'{formal_path}:{n}', name, init, formal_sha)
                counts['formal_v3_table_rows'] += 1
    with (out / 'candidate_overlap.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case_id','category','environment','init','scored_rows_same_environment_any_init',
                         'scored_rows_same_environment_and_init','scored_rows_same_environment_unknown_init'])
        for key,r in cases.items():
            name = r.get('name',r['task'])
            writer.writerow([key,r['category'],name,r['init_state_id'],env_counts[name],exact[key],unknown[name]])
    summary = dict(evidence=evidence, counts=counts, roots=[str(SHARED),str(ROOT)],
                   exact_matching_cases=sum(v>0 for v in exact.values()),
                   candidate_OOD_names_with_scored_records=sorted(n for n in by_official.values() if env_counts[n]),
                   unresolved_same_name_missing_init=dict(unknown), other_possible_source_paths=list(possible),
                   filesystem_or_json_errors=errors, scored_index_sha256=sha(out/'scored_sources.csv.gz'),
                   overlap_sha256=sha(out/'candidate_overlap.csv'), script_sha256=sha(__file__),
                   scope='Counts are source rows and may duplicate trials. Match by environment and initialization independently of policy seed. Covers loose metadata.json in the scoped trees and the v3 formal per-case table. Archives, other report schemas, symlink-only subtrees, unknown names and unpublished runs are outside coverage. No candidate policy was run or selected here.')
    (out / 'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('counts','exact_matching_cases','candidate_OOD_names_with_scored_records')},indent=2))


if __name__ == '__main__':
    main()
