"""Verify the case shard bindings and mandatory capacity/provenance checks."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from v33.common import now, sha, write

from .evaluate_pair import case_slice, load_admission
from .evaluation_manifest import ARMS, BASE, checked_evaluation


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    manifest, reference = checked_evaluation()
    selections = [case_slice(manifest, reference, index) for index in range(7)]
    assert [case for shard in selections for case in shard] == reference['cases']
    assert len({(arm, case['case_id']) for arm in ARMS for shard in selections for case in shard}) == 280
    with TemporaryDirectory() as temp:
        capacity = Path(temp) / 'capacity.json'
        training = Path(temp) / 'training.json'
        write(training, {'fixture': True})
        good = dict(passed=True, manifest_sha256=manifest['identity_sha256'], training_receipt_sha256=sha(training),
                    used_bytes=395_000_000_000, anticipated_bytes=4_000_000_000, cap_bytes=400_000_000_000,
                    storage_limit_bytes=900_000_000, per_case_bytes=64_000_000)
        write(capacity, good)
        assert load_admission(capacity, manifest, training) == good
        failures = [dict(manifest_sha256='bad'), dict(training_receipt_sha256='bad'),
                    dict(anticipated_bytes=5_000_000_001), dict(passed=False)]
        for change in failures:
            write(capacity, dict(good, **change))
            try:
                load_admission(capacity, manifest, training)
            except AssertionError:
                continue
            raise AssertionError(f'Invalid admission accepted: {change}')
    write(BASE / f"eval_CPU_{os.environ['SLURM_JOB_ID']}.json", dict(
        utc=now(), status='matched_evaluation_shards_and_capacity_CPU_verified', two_policies=2,
        paired_cases=140, expected_unique_rollouts=280, tested_rejections=len(failures),
        runtime_or_simulator_executed=False, new_rollouts=0,
        manifest_sha256=manifest['identity_sha256'],
        sources={name: sha(BASE / name) for name in
                 ('evaluate_pair.py', 'evaluation_manifest.py', 'qualify_evaluation_cpu.py')}))


if __name__ == '__main__':
    main()
