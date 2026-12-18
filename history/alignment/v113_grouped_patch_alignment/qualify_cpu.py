"""Check the actual vendored action head with an aligned representation adapter."""
import copy
import io
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from v33.common import now, sha, write
from v34.verify_training import same_values
from v111_scratch_multilayer_head.head import ScratchMultiLayerHead

from .model import GroupedPatchActionHead, group_patch_targets

BASE = Path(__file__).resolve().parent


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(113)
    head = GroupedPatchActionHead(32, video_dim=32, rank=4, teacher_dim=5).eval()
    baseline = ScratchMultiLayerHead(32, video_dim=32).eval()
    assert same_values(baseline.state_dict(), head.action_head.state_dict())
    features = {layer: (torch.randn(1, 784, 32) * 100).bfloat16() for layer in (8, 17, 27)}
    state, actions, mask = torch.randn(1, 1, 16), torch.randn(1, 8, 8), torch.ones(1, 8, 8)
    per_frame = torch.randn(1, 5, 2, 14, 14, 5, requires_grad=True)
    valid = torch.ones(1, 4, dtype=torch.bool)
    target, token_mask = group_patch_targets(per_frame, valid)
    normalized = F.normalize(per_frame.detach(), dim=-1)
    for t in (0, 1):
        for v in (0, 1):
            for r in (0, 9, 13):
                for c in (0, 4, 13):
                    flat = (((t * 14 + r) * 2 + v) * 14) + c
                    want = normalized[:, 0, v, r, c] if t == 0 else normalized[:, 1:, v, r, c].mean(dim=1)
                    assert torch.equal(target[:, flat], want)
    assert not target.requires_grad and token_mask.all()
    assert torch.equal(head.action_head.memory(head.action_features(features)), baseline.memory(features))
    torch.manual_seed(17)
    before = head.predict_action(features, state)
    torch.manual_seed(17)
    assert torch.equal(before, baseline.predict_action(features, state))

    incomplete_target, incomplete_mask = group_patch_targets(per_frame, torch.tensor([[1, 1, 1, 0]], dtype=torch.bool))
    assert incomplete_mask[:, :392].all() and not incomplete_mask[:, 392:].any()
    torch.manual_seed(31)
    control_fm, no_loss = head.training_losses(features, actions, mask, state, repeats=1)
    torch.manual_seed(31)
    aligned_fm, patch = head.training_losses(features, actions, mask, state, repeats=1,
                                             targets=target, token_mask=token_mask)
    torch.manual_seed(31)
    changed_fm, changed_patch = head.training_losses(features, actions, mask, state, repeats=1,
                                                     targets=-target, token_mask=token_mask)
    assert torch.equal(control_fm, aligned_fm) and torch.equal(aligned_fm, changed_fm)
    assert no_loss is None and not torch.equal(patch, changed_patch)
    adapted = head.action_features(features)
    tainted = incomplete_target.clone()
    tainted[:, 392:] = float('nan')
    assert torch.equal(head.patch_loss(adapted, incomplete_target, incomplete_mask),
                       head.patch_loss(adapted, tainted, incomplete_mask))

    # Patch supervision alone must reach the action-facing representation.
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    patch.backward()
    assert head.video_adapter_up.weight.grad.norm() > 0
    assert head.patch_projector[-1].weight.grad.norm() > 0
    assert head.action_head.projection.weight.grad is None and per_frame.grad is None
    opt.step()
    after_features = head.action_features(features)
    assert not torch.equal(after_features[17], features[17].float())
    assert after_features[8] is features[8] and after_features[27] is features[27]
    torch.manual_seed(17)
    after = head.predict_action(features, state)
    assert not torch.equal(after, before)

    # Prove a combined update is reproducible across an independent reload.
    head.train()
    buffer = io.BytesIO()
    torch.save(dict(model=head.state_dict(), optimizer=opt.state_dict(), rng=torch.random.get_rng_state()), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location='cpu', weights_only=True)

    def step(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        fm, alignment = model.training_losses(features, actions, mask, state, repeats=1,
                                              targets=target, token_mask=token_mask)
        (fm + .01 * alignment).backward()
        assert model.action_head.projection.weight.grad.norm() > 0
        assert model.video_adapter_down.weight.grad.norm() > 0
        optimizer.step()
        return copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()), torch.random.get_rng_state()

    expected = step(head, opt)
    loaded = GroupedPatchActionHead(32, video_dim=32, rank=4, teacher_dim=5).train()
    loaded_opt = torch.optim.AdamW(loaded.parameters(), lr=1e-4)
    loaded.load_state_dict(saved['model'], strict=True)
    loaded_opt.load_state_dict(saved['optimizer'])
    torch.random.set_rng_state(saved['rng'])
    actual = step(loaded, loaded_opt)
    assert same_values(expected, actual)
    head.eval()
    torch.manual_seed(17)
    with_projector = head.predict_action(features, state)
    del head.patch_projector
    torch.manual_seed(17)
    assert torch.equal(with_projector, head.predict_action(features, state))

    record = dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], status='passed_grouped_patch_action_head_CPU_contract',
                  real_vendored_small_head=True, C0_encoder_loaded=False, teacher_weights_loaded=False,
                  both_camera_native_indices_exact=True, all_four_future_frames_aggregated=True,
                  invalid_future_group_ignored=True, initial_actions_equal_to_same_random_head=True,
                  changing_teacher_only_changes_patch_loss=True, patch_only_update_changes_sampled_actions=True,
                  checkpoint_optimizer_next_update_exact=True, projector_removal_actions_exact=True,
                  policy_training_updates=0, new_rollouts=0,
                  sources={name: sha(BASE / name) for name in ('model.py', 'teacher.py', 'qualify_cpu.py')})
    write(BASE / 'CPU_completed.json', record)
    print(record, flush=True)


if __name__ == '__main__':
    main()
