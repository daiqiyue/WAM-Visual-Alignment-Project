"""Test deployed checkpoint identity and teacher-independent replay on CPU."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from v33.common import digest, now, sha, write
from v92_checkpoint_io.checkpoint import save

from .cohort import ARMS
from .deployment import restore_head
from .model import GroupedPatchActionHead

BASE = Path(__file__).resolve().parent


def create_fixture(seed):
    return GroupedPatchActionHead(32, video_dim=32, rank=4, teacher_dim=8, seed=seed)


def predict(model, features, proprio):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        return model.eval().predict_action(features, proprio)


def expect_rejection(model, initialization, config, checkpoint, coverage):
    try:
        restore_head(model, initialization, config, checkpoint, 5000, coverage)
    except AssertionError:
        return
    raise AssertionError('Accepted checkpoint with wrong model or integrity record')


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(113)
    features = {layer: torch.randn(1, 784, 32) for layer in (8, 17, 27)}
    proprio = torch.randn(1, 1, 16)
    coverage = dict(synthetic_fixture=True)
    config = dict(sources={}, role='synthetic CPU deployment fixture')
    config['identity_sha256'] = digest(config)
    counts = {}
    with TemporaryDirectory() as temporary:
        for index, arm in enumerate(ARMS):
            model = create_fixture(113)
            with torch.no_grad():
                model.video_adapter_up.weight.fill_(.01 * (index + 1))
            initialization = dict(arm=arm)
            optimizer = torch.optim.AdamW(model.parameters())
            path = Path(temporary) / f'{arm}.pt.gz'
            checkpoint = save(path, SimpleNamespace(model=model, initialization=initialization),
                              optimizer, 5000, coverage, config)
            expected = predict(model, features, proprio)
            loaded = create_fixture(227)
            counts[arm] = restore_head(loaded, initialization, config, checkpoint, 5000, coverage)
            del loaded.patch_projector
            assert torch.equal(expected, predict(loaded.requires_grad_(False), features, proprio))
            expect_rejection(create_fixture(227), dict(arm='different_arm'), config, checkpoint, coverage)
            expect_rejection(create_fixture(227), initialization, config,
                             dict(checkpoint, sha256='0' * 64), coverage)
    write(BASE / f"deployment_CPU_{os.environ['SLURM_JOB_ID']}.json", dict(
        utc=now(), status='synthetic_pair_deployment_CPU_verified', restored_tensors=counts,
        strict_arm_identity=True, checksum_rejection=True, loss_only_projector_removed_actions_exact=True,
        actual_train_updates=0, actual_rollouts=0, permanent_checkpoints=0,
        sources={name: sha(BASE / name) for name in ('deployment.py', 'qualify_deployment_cpu.py')}))


if __name__ == '__main__':
    main()
