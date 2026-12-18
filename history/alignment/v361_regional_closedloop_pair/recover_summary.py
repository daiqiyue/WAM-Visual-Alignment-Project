"""Resume the regional summary using the controllers that completed the evaluations."""

from unittest.mock import patch

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done

from . import compare


def run():
    jobs, traces = [], {}
    for arm in compare.ARMS:
        root = compare.RUN / arm / 'development'
        path, registry_path = root / 'dispatch.json', root / 'registry.json'
        state, registry = compare.read(path), compare.read(registry_path)
        assert state['registry'] == registry['identity_sha256']
        assert state['status'] == 'all_arms_independently_verified'
        events = state['arms'][compare.scoring.ARM]
        assert len(events['jobs']) == 7 and not events['errors']
        job = state['cpu_job']
        slurm_done(job)
        jobs.append(job)
        traces[str(path)] = sha(path)
        traces[str(registry_path)] = sha(registry_path)
    with patch.object(compare, 'EVAL_JOBS', tuple(jobs)):
        compare.run()
    source = compare.BASE / 'verified.json'
    outcome = compare.read(source)
    alternate = compare.read(compare.RUN / 'complete_paired_20261122.json')
    assert alternate['independently_verified_complete']
    assert all(v['successes'] == alternate['by_category'][k]['successes'] for k, v in outcome['metrics'].items())
    dest = compare.BASE / 'summary_recovery_20261122.json'
    assert not dest.exists()
    write(dest, dict(utc=now(), prior_failed_summary='7236838', original_evaluation_controllers=compare.EVAL_JOBS,
                     actual_completed_controllers=jobs, sources=traces, original_gpu_scores_unchanged=True,
                     same_results_as_independent_complete_readback=True, summary_sha256=sha(source)))


if __name__ == '__main__':
    run()
