"""Independent CPU manifest/state integrity check; no simulator or policy calls."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    torch.set_num_threads(1)
    p = json.loads((BASE/'case_manifest.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    history = json.loads((BASE/'history_inventory.json').read_text())
    assert history['identity_sha256'] == p['history_inventory_sha256']
    assert history['identity_sha256'] == digest({k:v for k,v in history.items() if k!='identity_sha256'})
    rule = json.loads((BASE/'selection_rule.json').read_text())
    assert p['selection_rule_sha256'] == rule['identity_sha256']
    rows = p['selected_initialization_rows']
    assert rows == [40,41,42] and not set(rows) & set(history['occupied_rows'])
    assert history['occupied_rows'] == list(range(9))
    excluded = {x['path'] for x in history['catalog_only_exclusions']}
    assert len(excluded) == 2
    occupied = set()
    for record in history['relevant_records']:
        if record['path'] not in excluded:
            occupied.update(record['initialization_rows'])
    assert occupied == set(history['occupied_rows'])
    for record in history['catalog_only_exclusions']:
        assert sha(record['path']) == record['sha256']
        catalog = json.loads(Path(record['path']).read_text())
        assert catalog['new_policy_rollouts'] == catalog['new_GPU_rendering'] == 0
        assert catalog['status'] == 'metadata_reservation_only_not_runnable_final'
    for record in history['additional_large_file_audit']:
        assert sha(record['path']) == record['sha256'] and not record['initialization_rows']
    arrays = {}
    for record in p['raw_initialization_file_bindings']:
        path = record['path']
        assert sha(path) == record['sha256']
        value = torch.load(path, map_location='cpu', weights_only=False)
        assert len(value) == record['rows'] and len(value) > max(rows)
        for a in rows:
            for b in list(occupied) + [i for i in rows if i != a]:
                assert np.max(np.abs(np.asarray(value[a])-np.asarray(value[b]))) > 1e-8
        arrays[path] = value
    assert len(arrays) == 20
    cases = p['cases']
    assert len(cases) == len({c['case_id'] for c in cases}) == 210
    assert not p['confirmatory_execution_admitted'] and p['new_rollouts'] == 0
    for case in cases:
        assert case['post_warmup_canonical_state_sha256'] is None
        assert 'canonical_start_reference' not in case and 'canonical_reference_sha256' not in case
        assert case['spec']['init_state_id'] in rows and case['spec']['policy_seed'] == 7
        array = np.asarray(arrays[case['raw_initial_state_file']][case['spec']['init_state_id']])
        header = json.dumps(dict(dtype=str(array.dtype), shape=list(array.shape)), sort_keys=True).encode()
        assert hashlib.sha256(header+array.tobytes()).hexdigest() == case['raw_stored_state_sha256']
        assert case['variant_previously_exposed'] == (case['suite'] == 'plus')
    counts = Counter((c['task_index'], c['category']) for c in cases)
    assert len(counts) == 40
    assert all(n == (3 if category == 'Clean' else 6) for (_,category),n in counts.items())
    summary = dict(status='completed_independent_CPU_manifest_verification',
        utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=p['identity_sha256'],
        verifier_source_sha256=sha(__file__), rows=rows, cases=210, tasks=10,
        raw_initialization_files_verified=20, stored_vectors_recomputed=210,
        raw_state_duplicate_tolerance_maxabs=1e-8,
        stored_vectors_distinct_from_old_rows=True,
        canonical_simulator_verification='not_run', new_policy_rollouts=0, new_GPU_jobs=0,
        scope='Known visual perturbations and new audited initialization rows only. '
              'Does not replace an unexposed-variant final test or establish independence from C0 pretraining. '
              'Historical full scan is snapshot/provenance checked, not independently rescanned here.')
    (BASE/'independent_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
