"""Select an actor from frozen appearance and two-view geometry readouts."""

from pathlib import Path

import numpy as np
from PIL import Image

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.clean_appearance_router.expanded_transport import TransportPolicy
from research_week_20261204.static_context_routing import live as context
from research_week_20261204.two_view_layout_guard import deploy as geometry


WEEK = Path(__file__).resolve().parents[1]
OLD_CONTEXT = WEEK/'static_context_routing/GPU_7592859/weights.json'
NEW_CONTEXT = WEEK/'static_context_routing/matched_render/GPU_7593492/weights.json'
GEOMETRY = WEEK/'two_view_layout_guard/GPU_7593619/thresholds.json'
CONTEXT = {'uniform': (OLD_CONTEXT, 'uniform'), 'matched_static': (NEW_CONTEXT, 'static'),
           'matched_uniform': (NEW_CONTEXT, 'uniform'), 'uniform_and_two_view': (OLD_CONTEXT, 'uniform'),
           'matched_static_and_two_view': (NEW_CONTEXT, 'static')}
GEOMETRIC = ('two_view', 'uniform_and_two_view', 'matched_static_and_two_view')
CHOICES = ('router','scene_registered','uniform','matched_static','matched_uniform','two_view',
           'uniform_and_two_view','matched_static_and_two_view')


def clean_weights():
    for path in (OLD_CONTEXT, NEW_CONTEXT):
        assert read(path.parent/'verified.json')['weights'] == sha(path)
    models = {path: read(path) for path in (OLD_CONTEXT, NEW_CONTEXT)}
    packed = {arm: ({task: context.pack(model) for task, model in models[path]['models'][kind].items()},
                    models[path]['thresholds'][kind]) for arm,(path,kind) in CONTEXT.items()}
    thresholds = geometry.read_fit(7593619)['thresholds']
    return packed, thresholds['two_view']


class ConfirmationPolicy(TransportPolicy):
    def reset(self):
        self.route_receipt = None
        return super().reset()

    def route(self, current):
        text = current.instruction
        method = self.condition
        if method == 'native' or text not in self.names:
            return dict(actor='native', raw_text_only=text not in self.names, appearance=None,
                        context=None, geometry=None)
        task = str(self.names[text])
        appearance = context.evaluate((current.image,current.wrist_image),self.params[task])
        original = 'retrieval' if appearance > self.threshold else 'native'
        actor, context_score, geo = original, None, None
        if method in CONTEXT:
            parameters, threshold = self.context_reference[method]
            context_score = context.score(context.appearance(current.image),parameters[task])
            actor = context.route(original,context_score,threshold)
        if original == 'retrieval' and method in GEOMETRIC:
            views = [np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX))
                     for x in (current.image,current.wrist_image)]
            obs = geometry.CurrentObservation(*views,current.proprio,text)
            grid = (geometry.teacher_grid(self.ext.teacher,obs,self.ext.dino_proj) @ self.ext.dino_out
                    ).reshape(2,14,14,32).cpu().numpy()
            geo = geometry.score.score(grid,current.proprio,self.cal[text]['geometry'],self.coeff[task])['two_view']
            if geo is not None and self.geometry_threshold is not None and geo['score'] > self.geometry_threshold:
                actor = 'native'
        return dict(actor=actor, original=original, appearance=appearance, context=context_score,
                    geometry=geo, raw_text_only=False)

    def action(self, current, seed):
        if not self.calls:
            self.route_receipt = self.route(current)
            self.arm_under_test = self.route_receipt['actor']
        return super().action(current,seed)
