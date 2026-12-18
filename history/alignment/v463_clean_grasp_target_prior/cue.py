"""Build a soft exterior-camera cue from original clean task geometry."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v432_causal_motion_attention.motion import LOG_ODDS

from . import projection


ROOT = Path(__file__).resolve().parent
CAMERA = ROOT.parent/'v142_projected_grasp/completed.json'
SUPPORT = ROOT/'support_verified.json'
SPLIT = ROOT.parents[1]/'dataset_split_v3.json'
read = projection.read


class CleanExternalCue:
    def __init__(self):
        clean, support, split = read(CAMERA), read(SUPPORT), read(SPLIT)
        assert clean['used_original_clean_proprio_only'] and not clean['used_Plus'] and clean['model_updates']==0
        assert support['plus_inputs']==support['optimizer_updates']==0
        task = {r['instruction']:r['task_index'] for r in split['episodes'] if r['split']=='train'}
        assert len(task)==10 and task.keys()==clean['camera_calibration'].keys()
        self.priors={}
        for instruction,label in task.items():
            camera=clean['camera_calibration'][instruction]['geometry']['external']
            region=support['per_task_regions'][str(label)]
            mask,fallback=projection.project_cells(region,camera)
            if fallback or mask.all():
                mask=np.zeros_like(mask)
            self.priors[instruction]=label,mask

    def weights(self,instruction,shifted=False):
        _,region=self.priors[instruction]
        mask=np.roll(region,(7,7),axis=(0,1)) if shifted else region
        return mask.astype(np.float32)*LOG_ODDS


def qualify():
    cue=CleanExternalCue()
    source=ROOT/'projection_verified.json'
    result=read(source)
    assert len(result['rows'])==48 and result['plus_fit_inputs']==0
    identity=read(projection.IDENTITY)
    scored=[]
    for row in result['rows']:
        reference=identity['cases'][row['case']]
        task=reference['reference_task']
        instruction=identity['benchmark_to_training'][str(reference['benchmark_task'])]['instruction']
        assert task==row['task']==cue.priors[instruction][0]
        left,right=(cue.weights(instruction,shifted) for shifted in (False,True))
        assert np.array_equal(np.sort(left.ravel()),np.sort(right.ravel()))
        y,x=row['target_cell']
        scored.append(dict(case=row['case'],step=row['step'],cells=int(np.count_nonzero(left)),
                           evidence_cells=row['arms']['task_region']['cells'],matched=bool(left[y,x]),shifted=bool(right[y,x]),
                           matched_using_plus_camera=row['arms']['task_region']['hit']))
    report={}
    for step in (64,192):
        rows=[r for r in scored if r['step']==step]
        assert len(rows)==24
        report[step]=dict(cases=len(rows),median_cells=float(np.median([r['cells'] for r in rows])),
                          hits=sum(r['matched'] for r in rows),shifted_hits=sum(r['shifted'] for r in rows),
                          same_cell_count=sum(r['cells']==r['evidence_cells'] for r in rows),
                          same_hit_status=sum(r['matched']==r['matched_using_plus_camera'] for r in rows))
    out=ROOT/'clean_camera_cue_verified.json'
    assert not out.exists()
    files=(Path(__file__),CAMERA,SUPPORT,SPLIT,source,projection.IDENTITY)
    write(out,dict(sources={str(f):sha(f) for f in files},report=report,rows=scored,
                   cue='Exposed development target labels enter scoring only. Policy cue reads instruction and fixed clean camera geometry.',
                   log_odds=LOG_ODDS,hard_mask=False,optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0))
    print('CLEAN_CAMERA_GRASP_CUE_VERIFIED',report,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('qualify',))
    parser.parse_args()
    qualify()
