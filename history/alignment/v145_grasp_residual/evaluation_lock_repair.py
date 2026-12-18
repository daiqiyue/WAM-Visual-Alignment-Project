"""Use a valid claim slug while preserving the frozen policy and case identities."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from importlib import import_module
import os
from pathlib import Path
import re
import shutil
from unittest.mock import patch

from v33.common import now, sha, write
from v34 import evaluation_claim
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v133_new_visual_motion import development as runner
from v146_wrist_correspondence_scale import development as controller


HERE = Path(__file__).resolve().parent
MODULES = {'v145': 'v145_grasp_residual.development', 'v146': 'v146_wrist_correspondence_scale.development'}
SLUGS = {'local_wrist_residual_10k': 'local_wrist_residual_ten_k', 'wrist_correspondence_20k': 'wrist_correspondence_twenty_k'}


def tests():
    assert len(set(SLUGS.values())) == len(SLUGS)
    assert all(re.fullmatch('[a-z_]+', slug) and not re.fullmatch('[a-z_]+', arm) for arm, slug in SLUGS.items())
    return dict(aliases_unique_and_valid=True, original_arm_identities_have_digits=True)


def clean_restart(target):
    out = target.OUT
    path = out / 'dispatch.json'
    with (out / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = target.read(path)
        assert observe(report['cpu_job'])[0].split()[0] in {'COMPLETED', 'CANCELLED'}
        if not report['jobs']:
            return
        assert target.ARM == 'local_wrist_residual_10k'
        assert report['status'] == 'shard_terminal_requires_review' and report['terminal'] == [0, '7200115', 'FAILED', '1:0']
        assert report['jobs'] == {'0': '7200115'} and observe('7200115') == ('FAILED', '1:0')
        log = target.BASE / 'evaluation-7200115.log'
        assert "assert re.fullmatch('[a-z_]+', arm)" in log.read_text()
        assert not (out / 'shard0/GPU_7200115').exists() and not target.proof(0).exists()
        assert not (target.ASSETS / 'evaluation' / 'rollouts' / 'clean').exists()
        backup = out / 'dispatch_before_lock_repair_7200115.json'
        assert not backup.exists()
        shutil.copyfile(path, backup)
        note = dict(utc=now(), original_gpu='7200115', original_log_sha256=sha(log), original_dispatch_sha256=sha(backup),
                    original_arm=target.ARM, filesystem_lock_only=SLUGS[target.ARM], policy_actions=0,
                    cpu_job=os.environ['SLURM_JOB_ID'], original_plan_sha256=sha(target.PLAN))
        report['jobs'].clear()
        report.pop('terminal')
        report.update(status='resuming_original_protocol_after_claim_fix', lock_repair=note, cpu_job=note['cpu_job'])
        write(path, report)
        write(out / 'lock_repair_7200115.json', note)


def run(scope, shard):
    tests()
    target = import_module(MODULES[scope])
    assert target.ARM in SLUGS
    if shard is None:
        clean_restart(target)

        def repaired_submission(args):
            assert Path(args[-2]) == target.BASE / 'DEVELOPMENT_GPU.sbatch' and int(args[-1]) in range(7)
            return submit([*args[:-2], str(HERE / 'LOCK_REPAIR_GPU.sbatch'), scope, args[-1]])

        with patch.object(controller, 'submit', repaired_submission):
            target.dispatch()
        return
    original_claim = evaluation_claim.claim

    @contextmanager
    def claim(base, arm, index):
        assert base == target.OUT and arm == target.ARM
        with original_claim(base, SLUGS[arm], index) as proof:
            yield proof

    with patch.object(evaluation_claim, 'claim', claim), target.context():
        runner.score(shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=tuple(MODULES))
    parser.add_argument('--shard', type=int, choices=range(7))
    args = parser.parse_args()
    run(args.scope, args.shard)
