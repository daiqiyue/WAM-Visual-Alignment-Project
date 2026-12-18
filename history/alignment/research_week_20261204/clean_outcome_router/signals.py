"""Initial-scene features and the frozen retrieval policy."""

import numpy as np
from PIL import Image

from research_week_20261204.clean_transfer_rank.features import candidate_distance, prepare
from research_week_20261204.scene_registered_demo.run import choose
from research_week_20261204.scene_retrieval_alignment.rank import posterior
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.local_grasp_likelihood.run import CurrentObservation, teacher_grid


def proposal(ext, observation, bank, cameras, models, native):
    small = [np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX))
             for im in (observation.image,observation.wrist_image)]
    obs = CurrentObservation(*small,observation.proprio,observation.instruction)
    grid = (teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
    layout, directions = posterior(grid,observation.proprio,cameras,models)
    pose = observation.proprio.astype(float)
    donor = choose(bank,pose,layout)
    shift,_ = prepare(donor,pose,layout,[])
    retrieval = commands(donor,shift,pose,0)
    assert retrieval.shape==native.shape==(8,7)
    action = dict(translation_gap=float(np.abs(native[:,:3]-retrieval[:,:3]).mean()),
                  rotation_gap=float(np.abs(native[:,3:6]-retrieval[:,3:6]).mean()),
                  gripper_gap=float(((native[:,6]<.5)!=(retrieval[:,6]<.5)).mean()),
                  native_translation=float(np.linalg.norm(native[:,:3],axis=1).mean()),
                  retrieval_translation=float(np.linalg.norm(retrieval[:,:3],axis=1).mean()),
                  wrist_height=float(pose[2]),fingers=float(np.abs(pose[-2:]).sum()))
    all_costs = sorted(candidate_distance(b,pose,layout) for b in bank)
    visual = dict(layout_shift=float(np.linalg.norm(directions[:,0],axis=1).mean()),
                  posterior_sharpening=float(np.linalg.norm(directions[:,1],axis=1).mean()),
                  donor_distance=float(np.sqrt(all_costs[0])),
                  donor_margin=float(np.sqrt(all_costs[1])-np.sqrt(all_costs[0])),
                  first_warp=float(np.linalg.norm(shift[0])))
    return donor,shift,retrieval,action,visual
