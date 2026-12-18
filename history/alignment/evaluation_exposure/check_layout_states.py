"""Verify the layout-specific state fixtures without constructing an environment."""
import json
from collections import Counter
from pathlib import Path

import torch

from v33.common import now, sha, write

from .inventory import DEVELOPMENT, OUT, REGISTRY


def main():
    torch.set_num_threads(1)
    tasks = [row['base_task_name'] for row in json.loads(DEVELOPMENT.read_text())['clean']]
    official = json.loads(REGISTRY.read_text())['libero_10']
    init = REGISTRY.parents[1] / 'init_files'
    layout = [row for row in official if row['category'] == 'Objects Layout']
    assert len(layout) == 312
    base_state = {}
    for task in tasks:
        path = init / 'libero_10' / f'{task}.pruned_init'
        raw = torch.as_tensor(torch.load(path, map_location='cpu', weights_only=False))
        assert raw.ndim == 2 and torch.isfinite(raw).all()
        base_state[task] = {'path': str(path), 'sha256': sha(path), 'state_width': raw.shape[1]}

    variants = []
    for row in layout:
        name = row['name']
        (task,) = (task for task in tasks if name.startswith(task + '_'))
        path = init / 'libero_newobj' / 'libero_10' / f'{name}.pruned_init'
        state = torch.as_tensor(torch.load(path, map_location='cpu', weights_only=False)).reshape(1, -1)
        assert state.numel() and torch.isfinite(state).all(), name
        variants.append({'name': name, 'asset_sha256': sha(path), 'state_width': state.shape[1],
                         'base_state_width': base_state[task]['state_width']})

    summary = {'utc': now(), 'official_variants': len(variants), 'finite_loaded_states': len(variants),
               'layout_state_width_distribution': dict(Counter(row['state_width'] for row in variants)),
               'different_width_than_base': sum(row['state_width'] != row['base_state_width'] for row in variants),
               'scope': 'Loaded the exact Objects Layout asset and applied the vendor reshape on CPU. No simulator resets or policies executed.'}
    write(OUT / 'layout_state_load_completed.json', dict(**summary, sources={
        'script_sha256': sha(__file__), 'registry_sha256': sha(REGISTRY)},
        base_state=base_state, variants=variants))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
