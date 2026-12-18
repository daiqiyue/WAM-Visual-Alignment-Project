"""Train-only episode cross-fitting for an optional action-readout alignment metric."""
import hashlib
import torch


def ridge(x, y, penalty):
    assert penalty > 0
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    if x.shape[1] <= x.shape[0]:
        weights = torch.linalg.solve(x.T @ x + penalty * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y)
    else:
        weights = x.T @ torch.linalg.solve(x @ x.T + penalty * torch.eye(x.shape[0], dtype=x.dtype), y)
    return weights, my - mx @ weights


def fit_innovation_probe(present_context, teacher_delta, actions, episode_ids,
                         split='train', folds=4, penalty=1.):
    assert split == 'train', 'Validation/OOD labels cannot fit the frozen metric'
    assert len(present_context) == len(teacher_delta) == len(actions) == len(episode_ids)
    assert present_context.device.type == teacher_delta.device.type == actions.device.type == 'cpu'
    episode_set = sorted(set(episode_ids))
    assert len(episode_set) >= folds >= 2
    # Sorting hashes and round-robin assignment guarantees nonempty episode folds.
    ordered = sorted(episode_set, key=lambda ep: hashlib.sha256(f'v66-fold:{ep}'.encode()).hexdigest())
    assignment = {ep: i % folds for i, ep in enumerate(ordered)}
    residual = torch.empty_like(actions, dtype=torch.float64)
    records = []
    for fold in range(folds):
        heldout = torch.tensor([assignment[ep] == fold for ep in episode_ids])
        train = ~heldout
        weights, bias = ridge(present_context[train], actions[train], penalty)
        residual[heldout] = actions[heldout].double() - present_context[heldout].double() @ weights - bias
        train_episodes = sorted({ep for ep, flag in zip(episode_ids, train.tolist()) if flag})
        heldout_episodes = sorted({ep for ep, flag in zip(episode_ids, heldout.tolist()) if flag})
        assert not set(train_episodes) & set(heldout_episodes)
        records.append(dict(fold=fold, train_episodes=train_episodes, heldout_episodes=heldout_episodes))
    future_weights, future_bias = ridge(teacher_delta.flatten(1), residual, penalty)
    current_weights, current_bias = ridge(present_context, actions, penalty)
    return dict(weights=future_weights.float(), bias=future_bias.float(),
                current_weights=current_weights.float(), current_bias=current_bias.float(),
                episode_folds=records, penalty=penalty, fitted_split='train',
                interpretation='Oracle future-teacher action readability, not a deployed future input or control benefit')
