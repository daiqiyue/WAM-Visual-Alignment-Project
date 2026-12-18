"""Check dispatch and case scoping against the real frozen manifest on CPU."""

from unittest.mock import Mock, patch

from v33.common import sha, write

from . import evaluate as e


def run():
    p = e.checked()
    protocol = e.RUNNER.reference.checked()[1]
    cases = e.cohort(e.clean.checked(), e.clean.baseline.anchor())
    prior_scope = e.RUNNER.reference.cases_for_shard
    prior_proof = e.RUNNER.proof
    clean_out = e.clean.OUT
    checks = []
    for arm in e.ARMS:
        for shard in e.SHARDS:
            def clean_entry(candidate, index, job):
                assert (candidate, index) == (arm, 0) and e.clean.OUT == e.OUT
                assert e.RUNNER.proof(0) == clean_out / arm / 'verified_shard0.json'
                assert [r['case_id'] for r in e.RUNNER.reference.cases_for_shard(protocol, shard)] == cases[str(shard)]
                if job is None:
                    e.clean.prior.score(arm, index)
                else:
                    e.RUNNER.audit(index, job, p, protocol)

            with (patch.object(e, 'gate'), patch.object(e.clean, 'serve', clean_entry),
                  patch.object(e.clean.prior, 'score', Mock()) as score,
                  patch.object(e.RUNNER, 'audit', Mock()) as audit):
                e.serve(arm, shard)
                score.assert_called_once_with(arm, shard)
                e.serve(arm, shard, 'cpu-fixture')
                audit.assert_called_once_with(shard, 'cpu-fixture', p, protocol)
            assert e.RUNNER.reference.cases_for_shard is prior_scope and e.RUNNER.proof is prior_proof
            assert e.clean.OUT == clean_out
            checks.append(dict(arm=arm, shard=shard, ordered_ids=cases[str(shard)]))
    gate = e.clean.ROOT / 'verified_clean.json'
    if not gate.exists():
        try:
            e.gate(p)
        except FileNotFoundError as err:
            assert err.filename == str(gate)
        else:
            raise AssertionError('missing clean proof unexpectedly accepted')
    dest = e.ROOT / 'fixture.json'
    assert not dest.exists()
    write(dest, dict(plan=p['identity_sha256'], source_sha256=sha(__file__), checks=checks,
                     model_forward=False, scores_written=False, hooks_restored=True))
    print('PROJECTED_BACKGROUND_CPU_SCOPE_OK', len(checks), flush=True)


if __name__ == '__main__':
    run()
