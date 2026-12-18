"""Three independent auxiliary objectives on the actor's actual memories."""
import torch
from torch.nn import functional as F


def current_views(tokens):
    """Cosmos order is [time, row, view*column], with 14x14 per camera."""
    batch, length, channels = tokens.shape
    assert length == 784
    values = tokens.reshape(batch, 2, 14, 2, 14, channels)[:, 0]
    return values.permute(0, 2, 1, 3, 4).reshape(batch, 2, 196, channels)


def relations(memories, teacher):
    target = F.normalize(current_views(teacher).float(), dim=-1)
    target_relation = target @ target.transpose(-1, -2)
    off_diagonal = ~torch.eye(196, dtype=torch.bool, device=teacher.device)
    losses = []
    for memory in memories:
        student = F.normalize(current_views(memory).float(), dim=-1)
        difference = student @ student.transpose(-1, -2) - target_relation
        losses.append(difference[..., off_diagonal].square().mean())
    loss = torch.stack(losses).mean()
    return loss, dict(patch_pairs_per_view=196 * 195, supervised_memories=len(memories))


def view_correspondences(teacher):
    target = F.normalize(current_views(teacher).float()[0], dim=-1)
    similarity = target[0] @ target[1].T
    top_two, indices = similarity.topk(2, dim=1)
    reverse = similarity.argmax(dim=0)
    external = torch.arange(196, device=teacher.device)
    wrist = indices[:, 0]
    valid = (reverse[wrist] == external) & (top_two[:, 0] >= 0.7)
    valid &= top_two[:, 0] - top_two[:, 1] >= 0.02
    return external[valid], wrist[valid]


def cross_view(memories, teacher):
    external, wrist = view_correspondences(teacher)
    if not len(external):
        return sum(memory.float().sum() * 0 for memory in memories), dict(matches=0, skipped_no_confident_correspondences=True)
    losses = []
    correct = []
    for memory in memories:
        student = F.normalize(current_views(memory).float()[0], dim=-1)
        logits = student[0] @ student[1].T / 0.1
        loss = (F.cross_entropy(logits[external], wrist) + F.cross_entropy(logits.T[wrist], external)) / 2
        losses.append(loss)
        correct.append((logits[external].argmax(dim=-1) == wrist).float().mean())
    return torch.stack(losses).mean(), dict(matches=len(external),
        matched_patch_retrieval_accuracy=float(torch.stack(correct).mean().detach()),
        skipped_no_confident_correspondences=False)


def temporal_stage(runtime, memories, item, bank):
    target = bank.target(item)
    candidates = target['descriptors'].to(memories[0].device)
    center = target['center'].to(memories[0].device)
    logits = []
    for memory in memories:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            projected = runtime.model.alignment_projector(memory)
        descriptor = current_views(projected).float().mean(dim=2).flatten(1)
        descriptor = F.normalize(descriptor - center[None], dim=-1)
        logits.append((descriptor @ candidates.T) / 0.1)
    positions = torch.arange(len(candidates), device=memories[0].device).float()
    distribution = torch.softmax(-0.5 * ((positions - target['target_index']) / 0.75).square(), dim=0)
    predictions = torch.cat(logits, dim=0)
    loss = -(F.log_softmax(predictions, dim=-1) * distribution[None]).sum(dim=-1).mean()
    error = (predictions.argmax(dim=-1).float() - target['target_index']).abs().mean()
    return loss, dict(anchor_episode=target['anchor_episode'], partner_episode=target['partner_episode'],
        anchor_index=target['anchor_index'], target_index=target['target_index'],
        stage_absolute_index_error=float(error.detach()), candidates=len(candidates),
        target_from_separate_episode=True, pair_split=item['split'])
