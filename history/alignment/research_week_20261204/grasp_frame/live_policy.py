"""Use a current-view grasp point prediction within the existing retrieval policy."""

from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..heldout_reporting.confirm_policy import ConfirmationPolicy
from ..scene_retrieval_alignment.direct import CurrentObservation, array_hash, teacher_grid
from . import control, visual


CONDITIONS = ('router', 'pinch_proprio_xyz', 'pinch_visual_xyz')


def translated_reference(donor, donor_pair, predicted_pair):
    """Use only the measured center shift. Keep the existing donor wrist orientation."""
    return control.object_reference(
        donor['pose'], donor_pair.mean(axis=0), Rotation.identity(),
        predicted_pair.mean(axis=0), Rotation.identity(), False,
    )


class GraspFramePolicy(ConfirmationPolicy):
    def configure(self, heads, episodes):
        assert set(heads['models']) == {'visual', 'proprio', 'shuffled'}
        assert all(r['split'] == 'train' for r in episodes)
        self.heads = heads
        self.role_slots = {tuple(role): i for i, role in enumerate(heads['roles'])}
        self.grasp_episodes = {(r['task'], r['episode']): r for r in episodes}
        assert len(self.grasp_episodes) == len(episodes)

    def reset(self):
        self.grasp_reference = None
        self.grasp_window = None
        self.grasp_report = None
        return super().reset()

    def predict_pair(self, current, row, arm):
        task, role = row['task'], row['role']
        priors = self.heads['priors'][f'{task}/{role}']
        position = np.asarray(priors['center'])
        camera = self.cal[current.instruction]['geometry']
        if arm == 'visual':
            images = [np.asarray(Image.fromarray(x).resize((128, 128), Image.Resampling.BOX))
                      for x in (current.image, current.wrist_image)]
            observation = CurrentObservation(*images, current.proprio, current.instruction)
            grid = (teacher_grid(self.ext.teacher, observation, self.ext.dino_proj) @ self.ext.dino_out)
            grid = grid.reshape(2, 14, 14, 32).cpu().numpy()
        else:
            grid = np.zeros((2, 14, 14, 32), dtype=np.float32)
        descriptor, mask = visual.image_features(grid, current.proprio, position, camera)
        onehot = np.zeros(len(self.role_slots))
        onehot[self.role_slots[(task, role)]] = 1
        predictors = np.r_[onehot, current.proprio, row['close'] - row['frame'], mask]
        if arm == 'visual':
            predictors = np.r_[predictors, descriptor]
        predicted = np.asarray(priors['endpoints']) + visual.infer(
            self.heads['models'][arm], predictors).reshape(2, 3)
        assert np.isfinite(predicted).all()
        return predicted

    def action(self, current, seed):
        k = self.calls * control.PACKET
        output = super().action(current, seed)
        if self.condition == 'router' or self.choice != 'retrieval':
            return output
        assert self.condition in CONDITIONS
        task = self.names[current.instruction]
        donor = self.selected
        r = self.grasp_episodes.get((task, donor['e']))
        if r is None or len(donor['cmd']) <= k:
            return output
        when = self.grasp_window
        if when is None:
            when = control.limits(r['close'], r['contact'], r['reopen'])
            self.grasp_window = when
        if not when[0] <= k < when[1]:
            return output
        begin = perf_counter()
        if k == when[0]:
            model = 'visual' if self.condition == 'pinch_visual_xyz' else 'proprio'
            predicted = self.predict_pair(current, r, model)
            donor_pair = np.asarray(r['points_world_m'])
            self.grasp_reference = translated_reference(donor, donor_pair, predicted)
            self.grasp_report = dict(task=task, donor=donor['e'], role=r['role'], begin=k, end=when[1], model=model,
                   center_shift_m=(predicted.mean(axis=0)-donor_pair.mean(axis=0)).tolist(), changed_packets=0)
        commands = control.commands(donor['cmd'], self.grasp_reference, current.proprio, k)
        result = output.copy()
        result[:len(commands), :6] = commands[:, :6]
        if np.any(result != output):
            self.grasp_report['changed_packets'] += 1
        self.trace[-1]['sha'] = array_hash(result)
        self.latencies[-1] += perf_counter() - begin
        return result
