"""Compare the original GPU teacher entry point with its archived clean reference."""

import os
from pathlib import Path
import time

import numpy as np

from v33.common import now,sha,write
from v513_short_phase_teacher.probe import ARCHIVE,ASSETS,TEACHER_RECEIPT,checked,read


HERE = Path(__file__).resolve().parent


def run():
    import torch
    from v6.data import Windows
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher,precision
    from v97_temporal_correspondence.objective import centered_unit
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    live_allocation()
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name().upper()
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p = checked()
    for f in read(TEACHER_RECEIPT)['files']:
        assert sha(ASSETS/'teacher'/f['name'])==f['sha256']
    point = p['samples'][0]
    assert point['old_reference']==0 and point['episode']==33 and point['old_frame']==64
    data = Windows('validation')
    item = data.get(0)
    assert item['episode_index']==33 and item['current_index']==64
    archive = read(ARCHIVE)
    assert sha(archive['GPU_result'])==archive['GPU_result_sha256']
    reference = next(r for r in read(archive['GPU_result'])['samples'] if r['split']=='validation' and r['index']==0)
    assert sha(reference['relation_file'])==reference['relation_sha256']
    with np.load(reference['relation_file'],allow_pickle=False) as saved:
        target = torch.from_numpy(saved['teacher_repeat']).cuda()
    teacher = Teacher()
    incoming = rng()
    current,_,_,metadata = teacher.targets(item,data)
    assert same_values(incoming,rng()) and metadata==reference['teacher_metadata']
    assert teacher.last_pixels.shape==(2,4,3,256,256)
    with torch.no_grad():
        raw = pool_video_tokens(teacher.encode(teacher.last_pixels.cuda()),4,16,8).reshape(1,2,64,1024)
        manual = (raw-teacher.mean.cuda())/teacher.std.cuda()
        fields = {'original_training_entry':current,'manual_current_only':manual}
        result = {}
        gram = {}
        for name,field in fields.items():
            with precision():
                value = centered_unit(field)
                g = value@value.mT
            gram[name] = g
            result[name] = dict(max_error=float((g-target).abs().max()),rms_error=float((g-target).square().mean().sqrt()),
                                dtype=str(field.dtype),shape=list(field.shape))
    output = HERE/f"result_{os.environ['SLURM_JOB_ID']}.json"
    assert not output.exists()
    write(output,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),
                      plan=p['identity_sha256'],reference=reference['relation_file'],reference_sha256=reference['relation_sha256'],
                      measurements=result,manual_original_field_max=float((manual-current).abs().max()),
                      manual_original_gram_max=float((gram['original_training_entry']-gram['manual_current_only']).abs().max()),
                      teacher_mean_dtype=str(teacher.mean.dtype),teacher_std_dtype=str(teacher.std.dtype),
                      wall_seconds=time.monotonic()-started,teacher_frozen=all(not v.requires_grad for v in teacher.model.parameters()),
                      optimizer_updates=0,new_rollouts=0,plus_inputs=0))
    print('TEACHER_ORIGINAL_GPU_REFERENCE',result,flush=True)


if __name__=='__main__':
    run()
