"""Count first trigger opportunities from exact previously executed native prefixes."""

import json
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v425_clean_trajectory_switch import gate as archive

from . import calibration
from .evaluate import checked, prior, read


def main():
    plan, protocol = checked()
    source = archive.HERE / 'verified_140.json'
    records = read(source)
    assert records['trials'] == 140
    cases = {r['case_id']: r for r in protocol['cases']}
    roster = prior.raw_roster()
    common = set(read(prior.HARD)['synopsis']['Background Textures']['failed_all'])
    rows = []
    for record in records['rows']:
        cid = record['case']
        case, native = cases[cid], roster[cid]
        directory = Path(record['metadata']).parent
        trace = directory / 'trajectory_route.jsonl'
        assert sha(trace) == record['trace_sha256']
        commands = np.load(directory / 'actions.npy', allow_pickle=False)
        original = np.load(Path(native['metadata']).with_name('actions.npy'), allow_pickle=False)
        limit = record['switch_step']
        end = limit if limit is not None else len(commands)
        np.testing.assert_array_equal(commands[:end], original[:end])
        if limit is None:
            np.testing.assert_array_equal(commands, original)
        first = read(case['canonical_start_reference'])
        rules = plan['thresholds'][archive.label(first['instruction'])]
        gate = calibration.Detector(rules)
        active = None
        seen = 0
        for index, line in enumerate(trace.read_text().splitlines()):
            note = json.loads(line)
            step = index * calibration.STRIDE
            assert note['step'] == step and note['actual_video_seed'] == case['spec']['policy_seed'] + index
            if limit is not None and step > limit:
                break
            if not index:
                with np.load(directory / 'first_current_before_guard.npz', allow_pickle=False) as state:
                    np.testing.assert_array_equal(state['proprio'], note['proprio'])
            closed = step > 0 and bool((original[step-calibration.STRIDE:step, 6] > 0).all())
            event = gate.observe(note['proprio'][:3], closed)
            seen += 1
            if event['active'] and active is None:
                active = step
        rows.append(dict(case=cid, category=record['category'], native_success=bool(native['success']),
                         truncated_at=limit, observed_native_replans=seen, earliest_trigger=active, common=cid in common))
    assert len({r['case'] for r in rows}) == len(rows) == 140
    stats = {}
    for group in ('Clean', 'Plus', 'Background Textures', 'Light Conditions', 'Sensor Noise', 'Common background failures'):
        chosen = [r for r in rows if r['category'] == group or group == 'Plus' and r['category'] != 'Clean'
                  or group == 'Common background failures' and r['common']]
        hits = [r for r in chosen if r['earliest_trigger'] is not None]
        stats[group] = dict(n=len(chosen), opportunities=len(hits), native_success_opportunities=sum(r['native_success'] for r in hits),
                            right_censored=sum(r['truncated_at'] is not None for r in chosen))
    output = calibration.ROOT / 'archived_opportunity.json'
    assert not output.exists()
    write(output, dict(plan=plan['identity_sha256'], source=sha(source), stats=stats, rows=rows,
                       new_scores=0, optimizer_updates=0))
    print('ARCHIVED_STALL_OPPORTUNITY', stats, flush=True)


if __name__ == '__main__':
    main()
