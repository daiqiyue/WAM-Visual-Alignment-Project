"""Resolve incomplete trial identifiers against saved physical evidence, without running policies."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from case_exposure import EXPANDED, HERE, read, sha


def main():
    out = HERE / 'exposure_CPU_7530907'
    audit = read(out / 'summary.json')
    assert sha(out / 'scored_sources.csv.gz') == audit['scored_index_sha256']
    assert sha(EXPANDED / 'protocol.json') == audit['evidence']['protocol']
    cases = read(EXPANDED / 'protocol.json')['cases']
    by_name = {r['name']: r for r in cases if 'name' in r}
    rows = []
    with gzip.open(out / 'scored_sources.csv.gz', 'rt') as stream:
        for r in csv.DictReader(stream):
            name = r['environment']
            if name and (name not in audit['unresolved_same_name_missing_init'] or r['init_state_id']):
                continue
            path = Path(r['source'])
            assert sha(path) == r['source_sha256']
            raw = path.parent / 'raw_initial_state.json'
            warm = path.parent / 'initial_sim_state.npy'
            kind, evidence, digest = 'unavailable', None, None
            if not name and raw.is_file():
                value = read(raw)
                same = any(Path(c['state_path']).resolve() == Path(value['source']).resolve()
                           and c['init_state_id'] == value['init_state_id'] for c in cases)
                kind = 'explicit_state_source_and_index_' + ('matches_candidate' if same else 'different')
                evidence, digest = raw, sha(raw)
            elif name and warm.is_file():
                values = np.load(warm, allow_pickle=False)
                assert values.ndim == 1 and np.isfinite(values).all()
                digest = hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()
                same = digest == by_name[name]['CPU_warm_physics_sha256']
                kind = 'saved_start_' + ('matches_candidate_warm' if same else 'differs_from_candidate_warm')
                evidence = warm
            rows.append(dict(source=path, environment=name, comparison=kind, evidence_path=evidence, hash_value=digest))
    assert len(rows) == sum(audit['unresolved_same_name_missing_init'].values()) + audit['counts']['completed_without_resolvable_name']
    data = io.StringIO(newline='')
    writer = csv.DictWriter(data, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    encoded = data.getvalue().encode()
    target = out / 'missing_identity_followup.csv'
    if target.exists():
        assert target.read_bytes() == encoded
    else:
        target.write_bytes(encoded)
    for path in audit['other_possible_source_paths']:
        meta = read(path)
        assert meta['success'] is None and meta['steps'] == 0 and meta['status'] == 'infrastructure_error'
    print(json.dumps(dict(categories=Counter(r['comparison'] for r in rows),
                          unscored_infrastructure_records=len(audit['other_possible_source_paths']),
                          result_sha256=sha(target)), indent=2))


if __name__ == '__main__':
    main()
