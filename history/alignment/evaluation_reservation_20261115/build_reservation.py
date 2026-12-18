"""CPU metadata reservation, not a rollout or an assertion of globally unseen data."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import os
import re
import numpy as np
import torch
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent
VENDOR = ROOT / 'alignment/vendor/LIBERO-plus/libero/libero'
INVENTORY = ROOT / 'alignment/evaluation_scope_20261115/long_variants_inventory.csv'


def main():
    torch.set_num_threads(1); assert not torch.cuda.is_initialized()
    assert not (BASE / 'reservation_manifest.json').exists()
    records = list(csv.DictReader(INVENTORY.open()))
    assert len(records) == 2519
    official = {r['name']: r for r in records}; assert len(official) == 2519
    paths = set()
    expression = re.compile(r'(protocol|evaluation|experiment_plan|training_plan|case.*plan|.*case.*manifest)', re.I)
    for folder in [ROOT, ROOT / 'alignment']:
        paths.update(p for p in folder.glob('*.json') if expression.search(p.name))
    for folder in (ROOT / 'alignment').iterdir():
        if folder.is_dir() and re.fullmatch(r'v\d+', folder.name):
            paths.update(p for p in folder.glob('*.json') if expression.search(p.name))
    paths.update((ROOT / 'alignment/evaluation_scope_20261115').glob('environment_smoke_plan*.json'))
    potential = collections.defaultdict(set); inputs = {}; parse_failures = []

    def visit(value, source):
        if isinstance(value, dict):
            for item in value.values(): visit(item, source)
        elif isinstance(value, list):
            for item in value: visit(item, source)
        elif isinstance(value, str) and value in official:
            potential[value].add(source)

    for path in sorted(paths):
        try:
            value = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as error:
            parse_failures.append(dict(source=str(path), error=str(error))); continue
        inputs[str(path.relative_to(ROOT))] = sha(path)
        visit(value, str(path.relative_to(ROOT)))
    # The exposed v3 final must be accounted for by its actual immutable protocol.
    final = json.loads((ROOT / 'final_protocol_v3.json').read_text())
    assert len(final['plus']) == 89 and all(case['name'] in potential for case in final['plus'])
    legacy = json.loads((ROOT / 'alignment/v34/training_plan.json').read_text())['evaluation']['cases']
    assert all(case['spec']['name'] in potential for case in legacy if case['suite'] == 'plus')
    state_metadata = {}; state_sources = {}

    def state_info(path, reshape):
        key = (str(Path(path)), reshape)
        if key not in state_metadata:
            filename = Path(path)
            assert filename.is_file(), str(filename)
            value = np.asarray(torch.load(filename, map_location='cpu', weights_only=False))
            if reshape: value = value.reshape(1, -1)
            assert value.ndim == 2 and len(value) > 0 and np.isfinite(value).all()
            state_sources[str(filename)] = sha(filename)
            state_metadata[key] = dict(rows=len(value), state_dimension=value.shape[1], sha256=state_sources[str(filename)])
        return state_metadata[key]

    cases = []; category_counts = collections.Counter(); reserved_counts = collections.Counter()
    for record in records:
        name = record['name']; row = dict(record)
        for key in ['suite_index', 'official_id', 'difficulty_level', 'base_task_index']: row[key] = int(row[key])
        reshape = row['official_reshape_one_state'] == 'True'
        state = state_info(row['official_initial_states'], reshape)
        assert Path(row['bddl']).is_file()
        row.update(case_id=f"long_official_{row['official_id']:04d}_i00_p07", suite='plus', init_state_id=0,
            policy_seed=7, trials=1, official_reshape_one_state=reshape,
            bddl_sha256=sha(row['bddl']), official_init_sha256=state['sha256'],
            available_init_rows=state['rows'], provided_state_dimension=state['state_dimension'],
            known_protocol_exposure=bool(potential[name]), exposure_sources=sorted(potential[name]),
            reservation='legacy_or_predeclared_development' if potential[name] else 'candidate_reserved_no_known_local_protocol',
            policy_execution='notrun_by_this_reservation', runtime_simulator_state_dimension_verified=False)
        cases.append(row); category_counts[row['category']] += 1
        if not potential[name]: reserved_counts[row['category']] += 1
    clean = []
    bases = json.loads((ROOT / 'alignment/evaluation_manifest.json').read_text())['clean']
    for task_index, task in enumerate(bases):
        name = task['base_task_name']; path = VENDOR / 'init_files/libero_10' / (name + '.pruned_init')
        state = state_info(path, False)
        assert state['rows'] >= 50, 'Do not invent missing clean states or shrink trials silently'
        for index in range(50):
            clean.append(dict(case_id=f'clean_t{task_index:02d}_i{index:02d}_p07', suite='clean',
                base_task_index=task_index, base_task_name=name, init_state_id=index, policy_seed=7,
                official_initial_states=str(path), official_init_sha256=state['sha256'],
                provided_state_dimension=state['state_dimension'], reservation='clean_reference_may_be_previously_exposed'))
    assert len(clean) == 500 and len({c['case_id'] for c in clean + cases}) == 3019
    columns = ['case_id', 'official_id', 'suite_index', 'category', 'difficulty_level', 'base_task_index', 'base_task_name',
        'name', 'init_state_id', 'policy_seed', 'available_init_rows', 'provided_state_dimension', 'known_protocol_exposure', 'reservation']
    with (BASE / 'long_case_inventory.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in cases)
    with (BASE / 'exposure_ledger.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['official_id', 'name', 'potential_exposure_source']); writer.writeheader()
        for name, sources in sorted(potential.items()):
            for source in sorted(sources):
                writer.writerow(dict(official_id=official[name]['official_id'], name=name, potential_exposure_source=source))
    protocol = dict(status='metadata_reservation_only_not_runnable_final', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        official_repo_commit='4976dc30028e805ff8094b55501d532c48fec182',
        clean_cases=clean, plus_cases=cases, clean_trials_per_policy=500, Plus_Long_trials_per_policy=2519,
        category_counts=dict(category_counts), candidate_reserved_counts=dict(reserved_counts),
        known_local_protocol_variants=len(potential), candidate_reserved_variants=2519 - len(potential),
        interpretation='Full Long variant inventory at official one-trial-per-perturbation default, not all four LIBERO-Plus suites. Candidate reserved pool excludes known/predeclared local protocols, not guaranteed globally unseen.',
        no_unseen_guarantee=['ReleasedC0 sawlibero_all; pretrainingindependence notproven.',
            'Otherprojects/chats/team members and image-only exposure notcomprehensively audited.',
            'Some recorded protocols may only be planned: conservative exclusion, not proof every case ran.',
            'Clean/Plus may share physical starts; reserving variants doesnot imply novel states.'],
        source_protocol_hashes=inputs, parse_failures=parse_failures,
        official_state_sources=state_sources, inventory_source_sha256=sha(INVENTORY),
        official_trial_default_source=dict(path=str(ROOT / 'alignment/vendor/LIBERO-plus/README.md'),
            sha256=sha(ROOT / 'alignment/vendor/LIBERO-plus/README.md'), line=89, default_trials=1),
        rendering_or_transitive_assets_verified=False,
        execution_gates=['Lock selectedmethods/matchedcontrols/checkpointSHA/trainingseeds before anyreservedpolicyoutcome.',
            'Selectconfiguration/checkpoint on independentcleanvalidation and exposeddevelopment only.',
            'Validate all category-aware officialinitialstates/language/robot mapping in actualnewrunner.',
            'NewLong runner mustpairpolicieswithsamecase, notforceclean==layout physicalstates.',
            'All3019perpolicy must execute or missingcases explicitlyreported; no cherry-picked cell exclusion.',
            'Freeze resource/storage/video policy based onmeasured artifacts before submission.',
            'No model weights/config chosen using reserved outcomes; never merge differentcheckpoint oldtrials asfullLong.'],
        training_use=False, new_training_updates=0, new_GPU_rendering=0, new_policy_rollouts=0,
        benchmark_success_rate=None, methods_and_model_hashes='notyetlocked; no launcherenabled',
        source_script_sha256=sha(__file__))
    protocol['identity_sha256'] = digest(protocol); write(BASE / 'reservation_manifest.json', protocol)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status=protocol['status'], categories=dict(category_counts), known_protocol_variants=len(potential),
        candidate_reserved_variants=protocol['candidate_reserved_variants'], statefiles=len(state_sources), parse_failures=len(parse_failures)), indent=2))


if __name__ == '__main__':
    main()
