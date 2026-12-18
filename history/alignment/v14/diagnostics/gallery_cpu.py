"""Fixed training-data gallery: first eligible training episode/current per task."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v14'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plan=json.loads((BASE/'paired_data/render_plan.json').read_text())
    storage=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    output=Path(storage['assets_root'])/'figures/v14_cached_training_data';output.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(10,2,figsize=(10.5,24),constrained_layout=True);selected=[]
    for task_id in range(10):
        episode=min((e for e in plan['episodes'] if e['raw_task_id']==task_id and e['split']=='train'),key=lambda e:e['episode_index'])
        meta_path=Path(plan['asset_root'])/f'episode_{episode["episode_index"]:06d}/metadata.json'
        metadata=json.loads(meta_path.read_text());assert metadata['status']=='completed_episode_image_cache'
        frame=min(int(k) for k in episode['current_windows'])
        with np.load(metadata['RGB_array_path']) as values:
            clean_index=int(np.flatnonzero(values['frames']==frame)[0]);bg_index=int(np.flatnonzero(values['current_frames']==frame)[0])
            clean=values['clean_RGB'][clean_index].copy();background=values['background_current_RGB'][bg_index].copy()
        for column,RGB in enumerate([clean,background]):
            axes[task_id,column].imshow(np.concatenate(list(RGB),axis=1));axes[task_id,column].set_xticks([]);axes[task_id,column].set_yticks([])
        axes[task_id,0].set_ylabel(f'Raw task {task_id}\nEP {episode["episode_index"]}, t={frame}',fontsize=9)
        quality=next(q for q in metadata['quality'] if q['frame']==frame)
        selected.append(dict(raw_task_id=task_id,episode_index=episode['episode_index'],frame=frame,instruction=episode['instruction'],
                             texture_family=quality['texture_family'],metadata=str(meta_path)))
    axes[0,0].set_title('Native clean: external | wrist',fontsize=12);axes[0,1].set_title('Same-state texture pair: external | wrist',fontsize=12)
    fig.suptitle('Cached training images before photometric augmentation\nFirst training episode per task; earliest planned current frame',fontsize=13)
    fig.savefig(output/'training_pairs.png',dpi=120);plt.close(fig)
    (output/'selection.json').write_text(json.dumps(dict(selection='First training episode by ID, earliest current frame; all10 tasks; no policy outcome selection',rows=selected),indent=2)+'\n')
    result=dict(status='completed_fixed_training_data_gallery',CPU_job=os.environ.get('SLURM_JOB_ID'),tasks=10,
                figure=str(output/'training_pairs.png'),selections=str(output/'selection.json'),new_training_updates=0,new_rollouts=0,
                human_review_claimed=False,scope='Actual native paired training data, before photometric/noise; not future video model predictions')
    (BASE/'training_jobs/gallery_CPU.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
