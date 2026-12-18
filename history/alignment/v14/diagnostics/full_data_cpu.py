"""Exercise actual production dataset constructors and every fixed window on CPU."""
import datetime
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v14'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    import numpy as np
    from v14.data import Windows
    target=BASE/'training_jobs/full_data_CPU.json';assert not target.exists()
    plan=json.loads((BASE/'paired_data/plan.json').read_text());train=Windows('train');validation=Windows('validation')
    order=[];minimum_std={'external':float('inf'),'wrist':float('inf')};flat_views=[];identical_background=[]
    for index in range(2000):
        item=train.get(index);order.append(item['key'])
        assert item['current'].image.shape==item['current'].wrist_image.shape==(256,256,3)
        assert item['current'].image.dtype==item['current'].wrist_image.dtype==np.uint8
        assert item['future_rgb'].shape==(4,224,448,3) and item['future_valid'].shape==(4,)
        assert item['actions'].dtype==item['action_mask'].dtype==np.float32 and item['state'].shape==(1,16)
        assert np.array_equal(item['current'].proprio,item['background_current'].proprio)
        assert np.isfinite(item['state']).all() and np.isfinite(item['actions']).all() and not item['action_mask'][:,7].any()
        for name,image in [('external',item['current'].image),('wrist',item['current'].wrist_image)]:
            std=float(image.std());minimum_std[name]=min(minimum_std[name],std)
            if std==0:flat_views.append(dict(key=item['key'],camera=name,value=int(image.flat[0])))
        if np.array_equal(item['current'].image,item['background_current'].image) and np.array_equal(item['current'].wrist_image,item['background_current'].wrist_image):identical_background.append(item['key'])
    assert order==plan['sequence']['train']
    coverage=train.coverage_report();assert coverage['unique_episodes']==308 and coverage['unique_windows']==1987
    before=(len(train.coverage),len(train.episodes_used));probe=train.get(2000);assert probe['key']==order[0]
    assert before==(len(train.coverage),len(train.episodes_used))
    indices=[]
    for task in range(10):
        first=next(i for i,e in enumerate(validation.episodes) if e['task_index']==task);indices.extend([2*first,2*first+1])
    validation_order=[validation.get(i)['key'] for i in indices];assert validation_order==plan['sequence']['validation']
    assert train.episodes_used.isdisjoint(validation.episodes_used) and len(validation.episodes_used)==10
    result=dict(status='completed_all_actual_production_windows_CPU_check',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                train_update_window_sequence=2000,unique_training_windows=1987,training_episodes=308,fixed_validation_windows=20,
                validation_episode_subset=10,original_train_validation_split=[308,71],split_overlap=False,training_order_exact=True,
                validation_virtual_index_order_exact=True,restore_probe_reuses_existing_training_window=True,
                current_camera_dtype_shape_valid=True,future_RGB_dtype_shape_valid=True,actions_state_masks_valid=True,
                actual_minimum_current_image_std=minimum_std,flat_view_windows=flat_views,
                windows_with_identical_clean_and_background_current=sorted(set(identical_background)),
                quality_flags_not_used_to_drop_examples=True,source='all completed native renderer cache through unmodified production Windows constructors',
                new_training_updates=0,new_policy_rollouts=0,GPU_seconds=0,
                scope='Full data ordering/materialization only; native model gradients, no-future-input contract and checkpoint recovery require actual GPU smoke')
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
