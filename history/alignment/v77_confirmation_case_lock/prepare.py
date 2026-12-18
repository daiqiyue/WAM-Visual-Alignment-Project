"""CPU-only case isolation: known perturbations, previously unlisted raw init rows.

Selection never reads success, reward, loss, or checkpoint scores. Stored-state
hashes are not claimed to be post-warmup simulator-state hashes.
"""
import csv
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
SHARED = Path('/path/to/shared')
FIELDS = {'init_state_id', 'init_state_index', 'initial_state_id', 'initial_state_index', 'init_id'}
PLURAL = {'init_state_ids', 'init_state_indices', 'initial_state_ids', 'init_ids'}
CASE_FIELDS = {'case_id', 'case_name', 'rollout_id'}
PRUNE = {'vendor', 'envs', 'env_overlay', 'node_modules', '__pycache__', '.git',
         'checkpoints', 'models', 'clip_assets'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def extract(value, found):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in FIELDS and isinstance(item, (int, str)) and str(item).isdigit():
                found.add(int(item))
            elif key in PLURAL and isinstance(item, list):
                found.update(int(x) for x in item if isinstance(x, (int, str)) and str(x).isdigit())
            elif key in CASE_FIELDS and isinstance(item, str):
                match = re.search(r'_i(\d+)(?:_|$)', item)
                if match:
                    found.add(int(match.group(1)))
            if isinstance(item, (dict, list)):
                extract(item, found)
    elif isinstance(value, list):
        for item in value:
            extract(item, found)


def history():
    cached = BASE/'history_resume.json'
    if cached.exists():
        return json.loads(cached.read_text())
    occupied, records, skipped, seen = set(), [], [], set()
    roots = [ROOT/'alignment', ROOT/'phase1', SHARED/'assets/cosmos_visual_alignment']
    for root in roots:
        for folder, directories, files in os.walk(root, followlinks=False):
            directories[:] = [d for d in directories if d not in PRUNE and not d.startswith('.')
                and not d.startswith('source_snapshot') and d != BASE.name
                and not (root == ROOT/'phase1' and d == 'assets')]
            for name in files:
                path = Path(folder)/name
                if path.suffix not in {'.json', '.jsonl', '.csv', '.yaml', '.yml'}:
                    continue
                real = path.resolve()
                if real in seen or not path.is_file():
                    continue
                seen.add(real)
                if path.stat().st_size > 64_000_000:
                    skipped.append(dict(path=str(path), reason='larger_than64MB'))
                    continue
                found = set()
                if path.suffix == '.csv':
                    with path.open() as stream:
                        reader = csv.DictReader(stream)
                        columns = set(reader.fieldnames or ())
                        if not columns & (FIELDS | PLURAL | CASE_FIELDS):
                            continue
                        for row in reader:
                            extract(row, found)
                else:
                    raw = path.read_bytes()
                    if not any(k.encode() in raw for k in FIELDS | PLURAL | CASE_FIELDS):
                        continue
                    if path.suffix == '.jsonl':
                        complete = raw[:raw.rfind(b'\n')+1]
                        for line in complete.splitlines():
                            extract(json.loads(line), found)
                    elif path.suffix in {'.yaml', '.yml'}:
                        import yaml
                        extract(yaml.safe_load(raw), found)
                    else:
                        extract(json.loads(raw), found)
                if found:
                    occupied.update(found)
                    records.append(dict(path=str(path), sha256=sha(path), initialization_rows=sorted(found)))
    return dict(occupied_rows=sorted(occupied), relevant_records=records,
                scanned_unique_files=len(seen), skipped=skipped,
                roots=[str(p) for p in roots], pruned_directory_names=sorted(PRUNE),
                scope='Available project protocols/configs/result metadata; symlink directories and source snapshots '
                      'not traversed. Not a claim about released C0 pretraining or unavailable/deleted records.')


def state_hash(value):
    array = np.asarray(value)
    assert array.dtype != object and np.isfinite(array).all()
    header = json.dumps(dict(dtype=str(array.dtype), shape=list(array.shape)), sort_keys=True).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    rule = json.loads((BASE/'selection_rule.json').read_text())
    assert rule['identity_sha256'] == digest({k:v for k,v in rule.items() if k!='identity_sha256'})
    assert not (BASE/'case_manifest.json').exists(), 'Never replace a locked manifest.'
    source = ROOT/'alignment/v73_native_evaluation/case_manifest.json'
    development = json.loads(source.read_text())
    assert development['identity_sha256'] == digest({k:v for k,v in development.items() if k!='identity_sha256'})
    audit = history()
    if audit['skipped']:
        (BASE/'history_incomplete.json').write_text(json.dumps(audit, indent=2)+'\n')
        raise RuntimeError('Unreviewed large metadata files; do not claim fresh rows.')
    templates, states, raw_values, bindings = {}, {}, {}, {}
    for case in development['cases']:
        spec = case['spec']
        environment = (case['suite'], case['task_index'], spec.get('name', spec['base_task_name']))
        templates.setdefault(environment, case)
        vendor = ROOT/('phase1/vendor/LIBERO' if case['suite']=='clean' else 'alignment/vendor/LIBERO-plus')
        path = vendor/'libero/libero/init_files/libero_10'/(spec['base_task_name']+'.pruned_init')
        key = str(path)
        if key not in states:
            values = torch.load(path, map_location='cpu', weights_only=False)
            states[key] = [state_hash(v) for v in values]
            raw_values[key] = np.stack([np.asarray(v, dtype=np.float64) for v in values])
            bindings[key] = dict(path=key, sha256=sha(path), rows=len(values))
    assert len(templates) == 70 and len(states) == 20
    common_count = min(map(len, states.values()))
    occupied = set(audit['occupied_rows'])
    old_hashes = {values[i] for values in states.values() for i in occupied if i < len(values)}
    tolerance = rule['numerical_duplicate_tolerance_maxabs']
    eligible = [i for i in range(rule['minimum_fallback_row'], common_count)
                if i not in occupied and not any(values[i] in old_hashes for values in states.values())
                and all(not any(np.max(np.abs(matrix[i]-matrix[j])) <= tolerance
                                for j in occupied if j < len(matrix)) for matrix in raw_values.values())]
    preferred = rule['preferred_rows']
    def distinct(chosen):
        return all(np.max(np.abs(matrix[a]-matrix[b])) > tolerance for matrix in raw_values.values()
                   for n, a in enumerate(chosen) for b in chosen[n+1:])
    if all(i in eligible for i in preferred) and distinct(preferred):
        selected = preferred
    else:
        selected = []
        for i in eligible:
            if distinct(selected+[i]):
                selected.append(i)
            if len(selected) == rule['rows_per_environment']:
                break
    assert len(selected) == 3, ('Not enough auditable fresh rows', eligible)
    cases = []
    for environment, original in sorted(templates.items()):
        for row in selected:
            spec = dict(original['spec'], init_state_id=row)
            vendor = ROOT/('phase1/vendor/LIBERO' if original['suite']=='clean' else 'alignment/vendor/LIBERO-plus')
            path = vendor/'libero/libero/init_files/libero_10'/(spec['base_task_name']+'.pruned_init')
            case_id = 'confirm_'+original['case_id'].rsplit('_i', 1)[0]+f'_i{row:02d}'
            cases.append(dict(case_id=case_id, suite=original['suite'], task_index=original['task_index'],
                category=original['category'], spec=spec,
                variant_previously_exposed=original['suite']!='clean',
                exposure='Known task/perturbation, initialization row absent from audited execution/planned-case records; catalog-only availability excluded; '
                         'not a new task, unseen perturbation, or assurance about C0 pretraining.',
                raw_initial_state_file=str(path), raw_initial_state_file_sha256=bindings[str(path)]['sha256'],
                raw_stored_state_sha256=states[str(path)][row],
                post_warmup_canonical_state_sha256=None,
                source_development_template_case=original['case_id']))
    assert len(cases) == 210 and len({c['case_id'] for c in cases}) == 210
    counts = Counter(c['category'] for c in cases)
    assert counts['Clean'] == 30 and sorted(counts.values()) == [30,60,60,60]
    audit['identity_sha256'] = digest(audit)
    (BASE/'history_inventory.json').write_text(json.dumps(audit, indent=2)+'\n')
    protocol = dict(utc=datetime.now(timezone.utc).isoformat(), role='Prelocked confirmation cases only; evaluation NOT RUN.',
        selection_rule_sha256=rule['identity_sha256'], history_inventory_sha256=audit['identity_sha256'],
        source_development_manifest_sha256=development['identity_sha256'], source_file_sha256=sha(source),
        preparation_source_sha256=sha(__file__), selected_initialization_rows=selected,
        raw_initialization_file_bindings=list(bindings.values()), cases=cases, cases_per_checkpoint=210,
        category_counts=dict(counts), task_count=10, candidate_training_seeds=[0,1,2],
        confirmatory_execution_admitted=False, new_rollouts=0,
        required_before_execution=['configuration/checkpoint selection locked using training/validation/development only',
            'matching controls and required three-seed models completed and strictly restored',
            'CPU recheck history isolation for newly executed cases since this lock',
            'strict H100/8462Y+ canonical starts captured and paired; raw hashes are not simulator hashes',
            'shared whole-directory storage check <=400GB and real Slurm admission'],
        inference_protocol='Preserve existing normalization, native positions, ten warmup steps,520step limit, '
                           'replan8. Resetcounter/cache/RNG7 eachtrial, chunkseeds7+j/8+j. '
                           'Only physical start and RNG rules paired, not entire trajectories.',
        interpretation='Long/LIBERO10 visual subset, known perturbations and new audited initializations. '
                       'Report raw task/category pairs and training-seed variation. '
                       'No final-result-based configuration/checkpoint choice and no claim of complete LIBERO-Plus.')
    protocol['identity_sha256'] = digest(protocol)
    (BASE/'case_manifest.json').write_text(json.dumps(protocol, indent=2)+'\n')
    (BASE/'CPU_verified.json').write_text(json.dumps(dict(status='completed_CPU_case_lock',
        manifest_sha256=protocol['identity_sha256'], initialization_rows=selected,
        environment_templates=70, raw_initial_state_files=20, cases=210,
        audited_records=len(audit['relevant_records']), scanned_metadata_files=audit['scanned_unique_files'],
        post_warmup_physics_verification='not_run', policy_rollouts='not_run', new_GPU_jobs=0),indent=2)+'\n')
    print(json.dumps(dict(manifest_sha256=protocol['identity_sha256'], selected_rows=selected,
        cases=210, category_counts=dict(counts), audited_records=len(audit['relevant_records']),
        scanned_metadata_files=audit['scanned_unique_files'], new_rollouts=0)))


if __name__ == '__main__':
    main()
