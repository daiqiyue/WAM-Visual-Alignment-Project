"""Verify paired actions and count genuinely new clean simulations."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


ARMS = ('geometry', 'start_penalty', 'grasp_penalty')


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def run(out):
    trials = {}
    evidence = {}
    full = []
    for t in range(10):
        trace = out / f'task_{t}/trials.jsonl'
        evidence[str(trace)] = hash_file(trace)
        for line in trace.read_text().splitlines():
            r = json.loads(line)
            assert r['task'] == t
            e, arm = r['episode'], r['arm']
            assert (e, arm) not in trials
            trials[e, arm] = r
        for f in (out / f'task_{t}').glob('episode_*_scores.json'):
            evidence[str(f)] = hash_file(f)
    ids = sorted({e for e, _ in trials})
    assert len(ids) == 70 and len(trials) == 210
    for e in ids:
        rows = [trials[e, arm] for arm in ARMS]
        t = rows[0]['task']
        assert len({tuple(r['initial']) for r in rows}) == 1
        assert len(rows[0]['initial']) == 7
        table = json.loads((out / f'task_{t}/episode_{e}_scores.json').read_text())
        row = dict(task=t, episode=e)
        for r in rows:
            arm = r['arm']
            chosen = min(table, key=lambda d: d['scores'][arm])
            assert r['source'] == chosen['donor']
            row[arm+'_success'] = r['success']
            row[arm+'_source'] = r['source']
            row[arm+'_steps'] = r['executed']
            row[arm+'_predicted_grasp_mismatch_cm'] = 100*np.sqrt(np.mean(chosen['contact_terms']))
            row[arm+'_record'] = r['record']
            for other in rows:
                if r['source'] == other['source']:
                    assert (r['success'], r['commands'], r['executed']) == (
                             other['success'], other['commands'], other['executed'])
        full.append(row)
    output = out / 'paired_cases.csv'
    with output.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(full[0]))
        writer.writeheader()
        writer.writerows(full)
    scores = {}
    for arm in ARMS:
        x = [trials[e, arm] for e in ids]
        z = [trials[e, 'geometry'] for e in ids]
        scores[arm] = dict(
            whole_success=sum(r['success'] for r in x),
            donor_changes=sum(a['source'] != b['source'] for a, b in zip(x, z)),
            records=Counter(r['record'] for r in x),
            wins=[a['episode'] for a, b in zip(x, z) if a['success'] > b['success']],
            losses=[a['episode'] for a, b in zip(x, z) if a['success'] < b['success']],
            mean_grasp_mismatch_cm=float(np.mean([r[arm+'_predicted_grasp_mismatch_cm'] for r in full])),
        )
    base, matched, new = [scores[a]['whole_success'] for a in ARMS]
    assert scores['geometry']['records']['executed'] == 10
    result = dict(episodes=len(ids), scores=scores,
                  eligible_for_development=new >= base+3 and new > matched,
                  raw_evidence=evidence, paired_cases=hash_file(output),
                  protocol=hash_file(out.parent/'protocol.md'))
    (out/'verified.json').write_text(json.dumps(result, indent=2))
    print({k:v for k,v in result.items() if k != 'raw_evidence'}, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
