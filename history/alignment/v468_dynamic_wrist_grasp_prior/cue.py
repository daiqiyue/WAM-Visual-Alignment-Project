"""Compute a moving-camera attention cue from only current proprioception and task."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v33.common import sha, write
from v263_wrist_mass_preserving import attention
from v432_causal_motion_attention.motion import LOG_ODDS

from . import probe


class CleanWristCue:
    def __init__(self):
        calibration = probe.read(probe.cue.CAMERA)
        support = probe.read(probe.SUPPORT)
        tr = probe.read(probe.cue.SPLIT)['episodes']
        tasks = {r['instruction']:r['task_index'] for r in tr if r['split'] == 'train'}
        assert calibration['used_original_clean_proprio_only'] and not calibration['used_Plus']
        assert support['plus_inputs'] == support['optimizer_updates'] == 0
        assert tasks.keys() == calibration['camera_calibration'].keys() and len(tasks) == 10
        self.by_instruction = {name:(task, support['per_task_regions'][str(task)],
                                     calibration['camera_calibration'][name]['geometry']['wrist'])
                               for name, task in tasks.items()}

    def weights(self, instruction, proprio, shifted=False):
        _, region, view = self.by_instruction[instruction]
        pose = np.asarray(proprio)
        assert pose.shape == (8,) and np.isfinite(pose).all()
        xyz, rotation = probe.geometry.point_and_rotation(pose, view, 'wrist')
        mask = probe.usable(probe.ellipsoid_mask(region, xyz, rotation, view['fovy']))
        if shifted:
            mask = np.roll(mask, (7, 7), axis=(0, 1))
        return mask.astype(np.float32) * LOG_ODDS


def qualify():
    attention.fixture()
    case_plan = probe.read(probe.PLAN)
    result = probe.ROOT / 'verified.json'
    evidence = probe.read(result)
    assert case_plan['identity'] == evidence['plan'] and evidence['plus_inputs'] == evidence['optimizer_updates'] == 0
    field = CleanWristCue()
    instruction = {entry[0]:name for name, entry in field.by_instruction.items()}
    observations = {r['episode']:r for r in evidence['rows'] if r['lead'] == 16}
    saved = []
    for spec in case_plan['held']:
        f = Path(spec['parquet'])
        assert sha(f) == spec['sha256']
        states, moves = probe.geometry.read_episode(SimpleNamespace(root=f.parents[2]),
                                                    dict(episode_index=spec['episode'], length=spec['length']))
        step = probe.projection.probe.first_approach(moves) - 16
        old = observations[spec['episode']]
        name = instruction[spec['task']]
        a, b = (field.weights(name, states[step], shift) for shift in (False, True))
        assert np.array_equal(b, np.roll(a, (7, 7), axis=(0, 1)))
        cell = tuple(old['target_cell'])
        assert np.count_nonzero(a) == old['arms']['rays']['cells']
        assert bool(a[cell]) == old['arms']['rays']['hit'] and bool(b[cell]) == old['arms']['shifted']['hit']
        saved.append(dict(episode=spec['episode'], cells=int(np.count_nonzero(a)), task=spec['task']))
    assert len(saved) == 71
    out = probe.ROOT / 'cue_verified.json'
    assert not out.exists()
    write(out, dict(source=sha(result), cue_code=sha(__file__), wrist_hook_fixture=True, same_geometric_weights=saved,
                    plus_inputs=0, optimizer_updates=0))
    print('CLEAN_DYNAMICAL_WRIST_CUE_VERIFIED', len(saved), flush=True)


if __name__ == '__main__':
    qualify()
