"""Extract frozen Theia descriptors from clean train/validation episodes only."""
import json
import random
import numpy as np
import torch
from .common import ASSETS, BASE, allocation, now, storage_check, write
from v6.data import Windows
from v6.teachers import PatchTeacher


def main():
    allocation()
    storage_check(2_000_000_000)
    ASSETS.mkdir(parents=True, exist_ok=True)
    destination = ASSETS / 'temporal_bank.pt'
    assert not destination.exists()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    teacher = PatchTeacher('theia')
    episodes = {}
    groups = {}
    train_states = []
    for split in ['train', 'validation']:
        data = Windows(split)
        for episode in data.episodes:
            number = episode['episode_index']
            table, frames = data.episode(number)
            indices = np.unique(np.linspace(0, len(table) - 1, min(16, len(table))).round().astype(int))
            images = [frames[camera][frame] for frame in indices for camera in ['image', 'wrist_image']]
            with torch.no_grad():
                descriptors = teacher.encode(images).mean(dim=(1, 2)).reshape(len(indices), -1).cpu()
            states = torch.tensor(np.stack([table.iloc[int(frame)]['observation.state'] for frame in indices]), dtype=torch.float32)
            episodes[number] = dict(split=split, task_index=episode['task_index'],
                frames=torch.tensor(indices), descriptors=descriptors, proprio=states)
            groups.setdefault(f"{split}:{episode['task_index']}", []).append(number)
            if split == 'train':
                train_states.append(states)
            print(json.dumps(dict(split=split, episode=number, completed_episodes=len(episodes))), flush=True)
    centers = {}
    for task in range(10):
        centers[task] = torch.cat([episodes[number]['descriptors'] for number in groups[f'train:{task}']]).mean(dim=0)
    scale = torch.cat(train_states).std(dim=0).clamp_min(0.01)
    assert len(set(number for group, numbers in groups.items() if group.startswith('train:') for number in numbers)
               & set(number for group, numbers in groups.items() if group.startswith('validation:') for number in numbers)) == 0
    payload = dict(episodes=episodes, groups=groups, task_centers=centers, state_scale=scale,
        teacher_identity=teacher.identity, input='original LIBERO-10 recorded RGB only',
        anchors_per_episode=16, target_role='loss only', train_only_normalization=True)
    temporary = destination.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(destination)
    write(BASE / 'temporal_bank_completed.json', dict(status='completed', utc=now(),
        path=str(destination), bytes=destination.stat().st_size,
        train_episodes=sum(e['split'] == 'train' for e in episodes.values()),
        validation_episodes=sum(e['split'] == 'validation' for e in episodes.values()),
        train_anchor_frames=sum(len(e['frames']) for e in episodes.values() if e['split'] == 'train'),
        validation_anchor_frames=sum(len(e['frames']) for e in episodes.values() if e['split'] == 'validation'),
        no_eval_images_or_perturbations=True))
    storage_check()


if __name__ == '__main__':
    main()
