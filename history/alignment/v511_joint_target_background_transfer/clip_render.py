"""Add causal camera clips to the existing exact-state renderer."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from v66_arps.temporal import TargetTimeline


BASE = Path(__file__).resolve().parent
OFFSETS = TargetTimeline().history


class History:
    def __init__(self, endpoints):
        self.indices = {lead:TargetTimeline().causal_clip(frame,frame+1) for lead,frame in endpoints.items()}
        self.wanted = set().union(*self.indices.values())
        self.endpoints = {frame:lead for lead,frame in endpoints.items()}
        self.frames = {}
        self.cursor = 0

    def save(self, images):
        if self.cursor in self.wanted:
            assert self.cursor not in self.frames
            self.frames[self.cursor] = tuple(np.array(image,copy=True,order='C') for image in images)

    def clips(self):
        lead = self.endpoints[self.cursor]
        indices = self.indices[lead]
        assert min(indices)>=0 and max(indices)==self.cursor
        return lead,np.asarray(indices),np.stack([self.frames[index] for index in indices],axis=1)


def fixture():
    track = History({32:22,16:38})
    for frame in range(39):
        track.cursor=frame
        track.save((np.full((2,2,3),frame),np.full((2,2,3),frame+50)))
        if frame in track.endpoints:
            _,indices,clips = track.clips()
            np.testing.assert_array_equal(indices,np.asarray(OFFSETS)+frame)
            np.testing.assert_array_equal(clips[:,:,0,0,0],np.stack((indices,indices+50)))
    assert set(track.frames)==track.wanted and len(track.frames)==8


def render(plan, part, suite, directory):
    from v325_temporal_background_causality import slots

    source = slots.checked()
    assert source['identity_sha256']==plan['render_source']
    _,fixed,_,_ = slots.replay.inputs(source['snapshot'])
    plus = source['parts'][part]
    cases = list(dict.fromkeys(source['pairs'][c] for c in plus)) if suite=='clean' else plus
    waiting = iter(cases)
    target = slots.replay.target_observation
    active_env,track,case,accumulated = None,None,None,None

    def capture(env,obs,selected,instruction):
        nonlocal active_env,track,case,accumulated
        observation,masks,camera = target(env,obs,selected,instruction)
        if env is not active_env:
            active_env = env
            case = next(waiting)
            parent = case if suite=='clean' else source['pairs'][case]
            ends = dict(zip(slots.replay.snapshots.LEADS,fixed['episodes'][parent]['frames'],strict=True))
            assert set(ends)=={32,16}
            track = History(ends)
            track.save((observation.image,observation.wrist_image))
            accumulated = {}
            advance = env.step

            def step(command):
                result = advance(command)
                track.cursor+=1
                if track.cursor in track.wanted:
                    cameras = slots.replay.starts.geometry.CAMERAS.values()
                    track.save(tuple(result[0][name+'_image'][::-1,::-1] for name in cameras))
                return result

            env.step = step
        else:
            lead,indices,clips = track.clips()
            np.testing.assert_array_equal(clips[0,-1],observation.image)
            np.testing.assert_array_equal(clips[1,-1],observation.wrist_image)
            accumulated.update({f'{lead}_indices':indices,f'{lead}_clips':clips})
            if len(accumulated)==4:
                np.savez_compressed(Path(directory)/f'causal_{case}.npz',**accumulated)
        return observation,masks,camera

    with (patch.object(slots,'BASE',BASE),patch.object(slots.replay,'target_observation',capture)):
        slots.render(part,suite,directory)
    assert next(waiting,None) is None
    assert all((Path(directory)/f'causal_{case}.npz').is_file() for case in cases)
