"""Current-observation-only wrist correction from the fixed clean atlas and readout."""

from pathlib import Path

import numpy as np

from v402_wrist_surface_consensus import verify as surface
from v403_wrist_foreground_protection import fit


BASE = Path(__file__).resolve().parent
ALPHA = .5
RGB_THRESHOLD = 16
ARMS = ('geometry', 'geometry_and_dino')


def blend(image, atlas_color, support, foreground):
    differing = (abs(image.astype(np.float32)-atlas_color)>RGB_THRESHOLD).any(-1)
    selected = support & ~foreground & differing
    if not selected.any():
        return image, selected
    new = image.copy()
    new[selected] = np.rint((1-ALPHA)*image[selected]+ALPHA*atlas_color[selected]).astype(np.uint8)
    assert np.array_equal(np.any(new!=image,axis=-1),selected)
    return new, selected


def fixture():
    image = np.zeros((5,5,3), dtype=np.uint8)
    color = np.full_like(image, 100)
    support = np.zeros((5,5),dtype=bool)
    support[1:4,1:4] = True
    masks = np.zeros_like(support)
    masks[2,2] = True
    result, edited = blend(image, color, support, masks)
    assert edited.sum() == 8 and not edited[2,2] and np.all(result[edited] == 50)
    assert blend(image,color,support,support)[0] is image


class AtlasCorrection:
    def __init__(self, readout):
        from transformers import Dinov2WithRegistersModel

        self.encoder = Dinov2WithRegistersModel.from_pretrained(str(fit.ENCODER),local_files_only=True).eval().requires_grad_(False).cuda()
        with np.load(readout,allow_pickle=False) as model:
            self.coef={name:model[name] for name in ARMS}
            self.threshold=dict(zip(ARMS,model['thresholds'],strict=True))
        bank = fit.read(fit.ATLAS)
        self.palettes={}
        for index, arm in bank['cells'].items():
            keys, colors = zip(*sorted((int(key),value) for key,value in arm.items()),strict=True)
            self.palettes[int(index)] = np.asarray(keys), np.asarray(colors)
        dataset=fit.read(fit.depth.geometry.CLEAN)
        self.tasks={e['instruction']:e['task_index'] for e in dataset['episodes'] if e['split']=='train'}
        self.rigs=fit.depth.geometry.rigs()
        assert set(self.tasks)==set(self.rigs)

    def apply(self, obs, arms=ARMS):
        from wrappers.models import CurrentObservation

        instruction = obs.instruction
        task = self.tasks[instruction]
        rig, table = self.rigs[instruction]
        support, _, color = surface.project(np.asarray(obs.proprio[:6],dtype=np.float64),rig,table,*self.palettes[task])
        geo = fit.spatial(task)
        features = {'geometry':geo}
        if 'geometry_and_dino' in arms:
            visual = fit.model_features(self.encoder,[obs.wrist_image])[0]
            features['geometry_and_dino'] = np.column_stack((geo,visual))
        outputs = {}
        for name in arms:
            cells = fit.pixels_protected(features[name]@self.coef[name],self.threshold[name])
            mask = cells[surface.GRID_IDS]
            new, edits = blend(obs.wrist_image,color,support,mask)
            changed = obs if new is obs.wrist_image else CurrentObservation(obs.image,new,obs.proprio,obs.instruction)
            outputs[name]=(changed, edits, mask)
        return outputs
