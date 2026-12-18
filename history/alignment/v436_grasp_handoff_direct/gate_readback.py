"""Count why the fixed rule did or did not hand off in audited rollouts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def disposition(alternate):
    closed = np.asarray(alternate)[:, 6] < .5
    assert closed.shape == (8,)
    if not closed.any():
        return 'secondary_stays_open'
    if closed[0]:
        return 'secondary_starts_closed'
    if any(closed[i:i + 3].all() for i in (1, 2, 3)):
        return 'accepted'
    if not closed[:4].any():
        return 'secondary_closes_after_first_four'
    return 'no_early_three_command_close'


def run(clean_only):
    count = 20 if clean_only else 140
    source = ROOT / f'verified_{count:03}.json'
    data = json.loads(source.read_text())
    assert len(data['rows']) == count and bool(data['complete']) == (not clean_only)
    rows = []
    for row in data['rows']:
        folder = Path(row['metadata']).parent
        logs = [json.loads(s) for s in (folder / 'grasp_handoff_trace.jsonl').read_text().splitlines()]
        assert sum(r['alternate'] is not None for r in logs) == row['shadow_plans']
        classified = Counter()
        for r in logs:
            if r['alternate'] is None:
                classified['primary_route_not_eligible' if r['route'] == 'donor' else 'primary_planned_close'] += 1
                assert not r['taken']
            else:
                label = disposition(r['alternate'])
                assert (label == 'accepted') == r['taken']
                classified[label] += 1
        assert classified['accepted'] == len(row['handoffs']) and sum(classified.values()) == len(logs)
        rows.append(dict(case=row['case'], category=row['category'], plans=len(logs),
                         route=row['route'], success=row['success'], v398=row['v398'], decisions=classified))
    categories = {r['category'] for r in rows}
    report = {}
    for category in sorted(categories):
        chosen = [r for r in rows if r['category'] == category]
        decisions = Counter()
        for item in chosen:
            decisions.update(item['decisions'])
        report[category] = dict(cases=len(chosen), route=Counter(r['route'] for r in chosen), decisions=decisions)
    out = ROOT / f'gate_readback_{count:03}.json'
    with out.open('x') as stream:
        json.dump(dict(scope='Counts from independently verified action traces', source_sha256=sha256(source.read_bytes()).hexdigest(),
                       categories=report, rows=rows), stream, indent=2)
        stream.write('\n')
    print('FROZEN_GRASP_RULE_OUTCOMES', report, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--clean-only', action='store_true')
    run(cli.parse_args().clean_only)
