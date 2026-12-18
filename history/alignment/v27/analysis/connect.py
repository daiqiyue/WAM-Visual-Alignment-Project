import json
import os
import subprocess
from .common import HERE,EV,BASE,EVALUATION,read,gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    gate();full=read(BASE/'evidence/full_submission.json');evaluation=read(EVALUATION/'pipeline_connection.json')
    curve=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+full['CPU_admission'],str(HERE/'curves.sbatch')],text=True).strip().split(';')[0]
    video_dispatch=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+evaluation['CPU_evaluation_dispatch'],str(HERE/'video_dispatch.sbatch')],text=True).strip().split(';')[0]
    with (EV/'pipeline_connection.json').open('x') as f:json.dump(dict(state='connected_not_run',CPU_full_curves=curve,
        CPU_video_dispatch=video_dispatch,AI_views=0,new_GPU_jobs=0,new_success_rate=None),f,indent=2)
    print('Curve and all40 video dependency connected',curve,video_dispatch,flush=True)


if __name__=='__main__':main()
