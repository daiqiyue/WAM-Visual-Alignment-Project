"""Recover legacy Plus start indices from executed manifests and archived evaluator code."""
import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from case_exposure import EXPANDED, HERE, ROOT, read, sha


def main():
    assert not torch.cuda.is_initialized()
    inventory = HERE / 'exposure_CPU_7530907'
    audit = read(inventory / 'summary.json')
    scan = inventory / 'scored_sources.csv.gz'
    assert sha(scan) == audit['scored_index_sha256']
    with gzip.open(scan, 'rt') as stream:
        original_hash = {r['source']: r['source_sha256'] for r in csv.DictReader(stream)}
    with (inventory / 'missing_identity_followup.csv').open() as stream:
        unresolved = [r for r in csv.DictReader(stream) if r['comparison'] == 'unavailable']
    aligned = ROOT / 'alignment'
    evaluator = aligned / 'scripts/evaluate_plus.py'
    bridge = aligned / 'v3/evaluate.py'
    evidence = aligned / 'evidence/implementation_sources.json'
    frozen = {r['file']: r['sha256'] for r in read(evidence)['files']}
    assert sha(evaluator) == frozen[str(evaluator.relative_to(ROOT))]
    lock = ROOT / 'formal_evaluator_lock_v3.json'
    assert sha(bridge) == read(lock)['source_sha256']['evaluate.py']
    assert "env.set_init_state(initial[spec.get('init_state_id',0)])" in evaluator.read_text()
    assert "result={**spec," in evaluator.read_text() and 'result=run(proxy,spec,dest' in bridge.read_text()

    v2_path = aligned / 'evaluation_manifest.json'
    v3_path = ROOT / 'development_protocol_v3.json'
    v2, v3 = read(v2_path), read(v3_path)
    candidate_protocol = EXPANDED / 'protocol.json'
    assert sha(candidate_protocol) == audit['evidence']['protocol']
    candidates = read(candidate_protocol)['cases']
    matched = []
    state_files = {}
    for r in unresolved:
        p = Path(r['source'])
        meta = read(p)
        assert sha(p) == original_hash[str(p)] and meta['status'] == 'completed' and meta['steps'] > 0
        assert meta['name'] == r['environment'] and 'init_state_id' not in meta
        if 'formal_v2' in p.parts:
            version = 'formal_v2'
            run = p.parents[1] / 'status.json'
            status = read(run)
            assert status['formal'] and status['manifest_identity'] == v2['identity_sha256']
            specs = [s for s in v2['formal_subset'] if s['id'] == meta['id']]
            assert p.parent.name == f"taskid{meta['id']:04d}"
        else:
            assert 'v3' in p.parts and p.parents[1].name == 'plus'
            version = 'development_v3'
            run = p.parents[2] / 'status.json'
            status = read(run)
            specs = [s for s in v3['plus'] if s['id'] == meta['id']]
        assert len(specs) == 1 and all(meta[k] == v for k, v in specs[0].items())
        assert 'init_state_id' not in specs[0]
        [logged] = [i for i in status['results'] if i.get('id') == meta['id']]
        assert all(logged[k] == v for k, v in meta.items())
        matches = [c for c in candidates if c.get('name') == meta['name']]
        assert len(matches) == 1
        case = matches[0]
        source = aligned / 'vendor/LIBERO-plus/libero/libero/init_files/libero_10' / (meta['base_task_name']+'.pruned_init')
        assert source.resolve() == Path(case['state_path']).resolve() and case['state_resolution'] == 'official_base'
        if source not in state_files:
            state_files[source] = (sha(source), np.asarray(torch.load(source, map_location='cpu', weights_only=False)))
        file_hash, rows = state_files[source]
        assert file_hash == case['state_file_sha256'] and rows.ndim == 2
        old_index, new_index = specs[0].get('init_state_id', 0), case['init_state_id']
        old, new = [np.ascontiguousarray(rows[i], dtype=np.float64) for i in (old_index, new_index)]
        assert np.isfinite(old).all() and np.isfinite(new).all()
        old_hash, new_hash = [hashlib.sha256(row.tobytes()).hexdigest() for row in (old,new)]
        assert new_hash == case['raw_float64_sha256']
        matched.append(dict(metadata=str(p), metadata_sha256=original_hash[str(p)], historical_protocol=version,
            run_record=str(run), run_sha256=sha(run), job=status['job_id'], case_id=case['case_id'],
            environment=case['name'], state_file_sha256=file_hash, recovered_index=old_index,
            candidate_index=new_index, historical_raw_sha256=old_hash, candidate_raw_sha256=new_hash,
            raw_start_matches=old_hash==new_hash))
    assert len(matched) == len({r['metadata'] for r in matched}) == 52
    out = HERE / ('legacy_starts_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    with (out / 'comparisons.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matched[0]))
        writer.writeheader()
        writer.writerows(matched)
    result = dict(records=len(matched), same_raw_start=sum(r['raw_start_matches'] for r in matched),
        group_counts=Counter(r['historical_protocol'] for r in matched),
        candidate_counts=Counter(r['case_id'] for r in matched),
        source_hashes={str(f):sha(f) for f in (Path(__file__), evaluator, bridge, evidence, lock, v2_path,
            v3_path, candidate_protocol, inventory/'missing_identity_followup.csv', out/'comparisons.csv')},
        boundary='Historical start inferred from archived code plus completed run metadata; raw vectors compared in the official asset. No historical simulator dump for these 52 records. Scan is limited to the indexed sources.',
        new_rollouts=0)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__ == '__main__':
    main()
