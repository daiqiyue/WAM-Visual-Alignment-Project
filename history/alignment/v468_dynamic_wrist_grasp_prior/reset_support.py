"""Evaluate the clean-derived moving wrist cue on archived actual reset observations."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v426_periodic_context_guard.screen import array_hash
from v462_gripper_only_retrieval import evaluate as endpoint

from . import cue, probe


def run():
    field = cue.CleanWristCue()
    exterior = probe.cue.CleanExternalCue()
    accepted = probe.ROOT / 'cue_verified.json'
    assert probe.read(accepted)['cue_code'] == sha(cue.__file__)
    reference = endpoint.anchor()
    cases, hashes, coincidences = [], {}, defaultdict(set)
    for name, rec in reference.items():
        folder = Path(rec['metadata']).parent
        stored = folder / 'first_current_before_guard.npz'
        receipt = folder / 'canonical_start_guard.json'
        guard = probe.read(receipt)
        assert guard['passed']
        starts = guard['actual']
        with np.load(stored, allow_pickle=False) as frame:
            pose = frame['proprio']
            instruction = str(frame['instruction'].item())
        identity = array_hash(pose)
        assert identity == starts['proprio_sha256'] and instruction == starts['instruction']
        a, b = (field.weights(instruction, pose, shift) for shift in (False, True))
        assert np.array_equal(np.roll(a, (7, 7), axis=(0, 1)), b)
        cells = int(np.count_nonzero(a))
        mask_hash = array_hash(a)
        coincidences[(instruction, identity)].add(mask_hash)
        cases.append(dict(case=name, task=rec['task_index'], category=rec['category'], wrist_cells=cells,
                          same_wrist_cells_after_shift=int(np.count_nonzero(b)),
                          exterior_cells=int(np.count_nonzero(exterior.weights(instruction))), mask_sha256=mask_hash))
        hashes[str(stored)] = sha(stored)
        hashes[str(receipt)] = sha(receipt)
    assert len(cases) == 140 and all(len(group) == 1 for group in coincidences.values())
    summary = {}
    for category in ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        group = [r for r in cases if r['category'] == category]
        assert len(group) == (20 if category == 'Clean' else 40)
        counts = np.asarray([r['wrist_cells'] for r in group])
        summary[category] = dict(cases=len(group), active=int((counts > 0).sum()), median_cells=float(np.median(counts)),
                                 max_cells=int(counts.max()), exterior_cells_median=float(np.median([r['exterior_cells'] for r in group])))
    out = probe.ROOT / 'reset_support_verified.json'
    assert not out.exists()
    write(out, dict(sources={str(f):sha(f) for f in (accepted, Path(__file__), endpoint.ANCHOR)},
                    observed_reset_hashes=hashes, rows=cases, summary=summary,
                    distinct_current_task_poses=len(coincidences), plus_fit_inputs=0, new_rollouts=0, optimizer_updates=0))
    print('CLEAN_WRIST_ARCHIVED_RESET_SUPPORT', summary, flush=True)


if __name__ == '__main__':
    run()
