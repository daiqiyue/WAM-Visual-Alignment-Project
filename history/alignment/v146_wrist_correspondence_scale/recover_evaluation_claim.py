"""Use an alphabetic lease key without changing the recorded 20k policy arm."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import now, sha, write
from v34 import evaluation_claim
from v110_key_selected_evaluation.dispatch_ood import observe, submit

from . import development as dev
from . import recover_20k as recovered


FAILED = '7206363'
CONTROLLER = '7203285'
REGISTRATION_KEY = 'wrist_correspondence_twenty_k'
RECEIPT = dev.OUT / 'claim_key_recovery.json'
ENTRY = dev.BASE / 'EVALUATION_CLAIM_RETRY_GPU.sbatch'
CLAIM = evaluation_claim.claim


@contextmanager
def claim_with_compatible_key(base, arm, shard):
    assert arm == dev.ARM == 'wrist_correspondence_20k'
    with CLAIM(base, REGISTRATION_KEY, shard) as owner:
        yield owner


def test_claim():
    with TemporaryDirectory(prefix='v146-claim-key-') as directory:
        root = Path(directory)
        slot = root / 'evaluation_claims' / REGISTRATION_KEY / 'shard0'
        with claim_with_compatible_key(root, dev.ARM, 0) as owner:
            assert owner['arm'] == REGISTRATION_KEY and (slot / 'owner.json').is_file()
        assert not slot.exists() and dev.ARM == 'wrist_correspondence_20k'
        assert len(list((root / 'evaluation_claim_history').glob('*.json'))) == 1
    return True


def recover():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and test_claim()
    current = dev.OUT / 'dispatch.json'
    archive = dev.OUT / f'dispatch_original_{FAILED}.json'
    with (dev.OUT / 'dispatch.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not RECEIPT.exists()
        p, protocol = dev.checked()
        state = dev.read(current)
        training = recovered.read(recovered.BASE / 'submission.json')
        assert training['training_job'] == '7203284' and observe('7203284') == ('COMPLETED', '0:0')
        assert state['cpu_job'] == CONTROLLER and observe(CONTROLLER) == ('COMPLETED', '0:0')
        assert state['terminal'] == [0, FAILED, 'FAILED', '1:0'] and state['jobs'] == {'0': FAILED}
        assert observe(FAILED) == ('FAILED', '1:0')
        log = dev.BASE / f'evaluation-{FAILED}.log'
        assert "re.fullmatch('[a-z_]+', arm)" in log.read_text()
        assert not (dev.OUT / 'shard0' / f'GPU_{FAILED}').exists() and not dev.proof(0).exists()
        assert not (dev.OUT / 'evaluation_claims' / REGISTRATION_KEY / 'shard0').exists()
        cases = [row['case_id'] for row in dev.reference.cases_for_shard(protocol, 0)]
        assert len(cases) == 20 and not any((dev.ASSETS / 'evaluation' / 'rollouts' / 'clean' / k).exists() for k in cases)
        if not archive.exists():
            archive.write_bytes(current.read_bytes())
        assert sha(archive) == sha(current)
        retry = submit(['--time-min=00:35:00', '--nodelist=' + dev.NODES[0], str(ENTRY), '0'])
        assert retry
        state['jobs']['0'] = retry
        state.pop('terminal')
        state.pop('training_terminal', None)
        state.update(status='resuming_zero_action_claim_key_failure', utc=now(), cpu_job=os.environ['SLURM_JOB_ID'])
        write(current, state)
        write(RECEIPT, dict(utc=now(), failed=FAILED, replacement=retry, original_plan_sha256=sha(dev.PLAN),
              original_weights_sha256=p['point']['receipt']['sha256'], original_log_sha256=sha(log),
              original_dispatch_sha256=sha(archive), original_case_count=0, recorded_model_arm=dev.ARM,
              claim_only_key=REGISTRATION_KEY,
              execution_sha256={str(f): sha(f) for f in (Path(__file__), ENTRY)}))
    print(retry, flush=True)

    def use_compatible_launcher(args):
        return submit([str(ENTRY) if value == str(dev.BASE / 'DEVELOPMENT_GPU.sbatch') else value for value in args])

    def accepted_training(path):
        return recovered.read(recovered.BASE / 'submission.json') if Path(path) == dev.TRAIN / 'submission.json' else recovered.read(path)

    with patch.multiple(dev, submit=use_compatible_launcher, read=accepted_training):
        dev.dispatch()


def score(shard):
    receipt = dev.read(RECEIPT)
    assert receipt['recorded_model_arm'] == dev.ARM and receipt['claim_only_key'] == REGISTRATION_KEY
    assert all(sha(f) == h for f, h in receipt['execution_sha256'].items())
    plan, _ = dev.checked()
    assert receipt['original_plan_sha256'] == sha(dev.PLAN)
    assert receipt['original_weights_sha256'] == plan['point']['receipt']['sha256']
    with patch.object(evaluation_claim, 'claim', claim_with_compatible_key), dev.context():
        dev.runner.score(shard)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--shard', type=int, choices=range(7))
    cli.add_argument('--test', action='store_true')
    args = cli.parse_args()
    if args.test:
        test_claim()
    elif args.shard is None:
        recover()
    else:
        score(args.shard)
