"""Bind the frozen plan hashes to the in-memory checkpoint serializer."""

import json
import sys
from unittest.mock import patch

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done
from . import audit,trial


FAILED='7209110'


def serialization_contract(plan):
    assert 'sources' not in plan and plan['source_sha256']
    return dict(plan,sources=plan['source_sha256'])


def run():
    original=trial.native.recovery.roundtrip

    def adapt(runtime,optimizer,dataset,plan):
        return original(runtime,optimizer,dataset,serialization_contract(plan))

    with patch.object(trial.native.recovery,'roundtrip',adapt):
        trial.run()


def verify(job):
    slurm_done(job)
    old=trial.BASE/f'GPU_{FAILED}'/'four_sites_updates.jsonl'
    replacement=trial.BASE/f'GPU_{job}'/'four_sites_updates.jsonl'
    lines=old.read_text().splitlines()
    reexecuted=replacement.read_text().splitlines()
    assert len(lines)==len(reexecuted)==trial.SHORT
    assert all(json.loads(before)==json.loads(after) for before,after in zip(lines,reexecuted,strict=True))
    audit.run(job)
    write(trial.BASE/'restore_recovery_verified.json',dict(utc=now(),failed_job=FAILED,successful_job=job,
                    original_trace_sha256=sha(old),fresh_trace_sha256=sha(replacement),previous_512_updates_exact=True,
                    verified_sha256=sha(trial.BASE/'verified.json'),plan_and_schedule_unchanged=True))


if __name__=='__main__':
    verify(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='--verify' else run()
