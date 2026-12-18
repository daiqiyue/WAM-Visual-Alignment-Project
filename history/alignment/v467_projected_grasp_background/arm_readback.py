"""Confirm a terminal background shard, including the actual action blocks and latency."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v166_clean_object_motion_readout.probe import slurm_done

from . import evaluate as e


def run(arm, shard):
    plan = e.checked()
    proof = e.OUT / arm / f'verified_shard{shard}.json'
    saved = e.read(proof)
    slurm_done(saved['job'])
    assert saved['eval_plan_sha256'] == e.read(proof.with_name('plan.json'))['identity_sha256']
    assert [r['case_id'] for r in saved['rows']] == plan['cases'][str(shard)]
    original = e.clean.baseline.anchor()
    field = e.clean.probe.cue.CleanExternalCue()
    rows, sources = [], {str(proof):sha(proof), str(e.clean.baseline.ANCHOR):sha(e.clean.baseline.ANCHOR)}
    for trial in saved['rows']:
        key = trial['case_id']
        ref = original[key]
        checked = e.traces(trial, ref, field, arm)
        timings = [Path(t['metadata']).with_name('policy_timing.json') for t in (trial, ref)]
        values = []
        for path, record in zip(timings, (trial, ref), strict=True):
            audit = e.read(path)
            series = np.asarray(audit['seconds'], dtype=np.float64)
            assert len(series) == (record['steps'] + 7) // 8 and np.isfinite(series).all() and (series > 0).all()
            assert audit['online_teacher'] is False
            sources[str(path)] = sha(path)
            values.append(float(np.median(series)))
        rows.append(dict(case=key, native=bool(ref['success']), **checked, median_command_latency_seconds=values))
    assert len(rows) == 20
    info = dict(arm=arm, job=saved['job'], shard=shard, cases=len(rows), successes=sum(r['success'] for r in rows),
                native_successes=sum(r['native'] for r in rows), gains=[r['case'] for r in rows if r['success'] and not r['native']],
                losses=[r['case'] for r in rows if r['native'] and not r['success']],
                changed=sum(r['first_changed_command'] is not None for r in rows),
                median_episode_latency_seconds=np.median([r['median_command_latency_seconds'] for r in rows], axis=0).tolist())
    target = e.ROOT / f'arm_{arm}_shard{shard}.json'
    assert not target.exists()
    write(target, dict(plan=plan['identity_sha256'], sources=sources, results=info, rows=rows,
                       latency_order=[arm, 'archived_native'], latency_note='Different real allocations, descriptive runtime only.'))
    print('PROJECTED_BACKGROUND_TERMINAL_ARM_VERIFIED', info, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=e.ARMS)
    parser.add_argument('shard', type=int, choices=e.SHARDS)
    options = parser.parse_args()
    run(options.arm, options.shard)
