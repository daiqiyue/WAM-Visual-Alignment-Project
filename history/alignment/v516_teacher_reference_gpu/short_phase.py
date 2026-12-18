"""Complete the original short-phase contrast using the verified H100 teacher."""

import os
from pathlib import Path
import time

import numpy as np

from v33.common import now,sha,write
from v513_short_phase_teacher import probe as original


HERE = Path(__file__).resolve().parent


def run():
    import torch
    from v6.data import Windows
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher,precision
    from v97_temporal_correspondence.objective import centered_unit
    from v506_paired_visual_readout.objective import readout_relation
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    start = time.monotonic()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan = original.checked()
    for f in original.read(original.TEACHER_RECEIPT)['files']:
        assert sha(original.ASSETS/'teacher'/f['name'])==f['sha256']
    frozen = Teacher()
    data = Windows('validation')
    proof = original.read(original.ARCHIVE)
    assert sha(proof['GPU_result'])==proof['GPU_result_sha256']
    refs = {r['index']:r for r in original.read(proof['GPU_result'])['samples'] if r['split']=='validation'}

    @torch.no_grad()
    def field(images,indices):
        clips = [images[c][list(indices)] for c in ('image','wrist_image')]
        pixels = frozen.processor(videos=clips,return_tensors='pt')['pixel_values_videos'].float().cuda()
        assert pixels.shape==(2,4,3,256,256)
        output = pool_video_tokens(frozen.encode(pixels),4,16,8).reshape(1,2,64,1024)
        return (output-frozen.mean.cuda())/frozen.std.cuda()

    rows = []
    with torch.no_grad(),precision():
        for item in plan['samples']:
            table,images = data.episode(item['episode'])
            assert data.spec(item['old_reference'])['episode_index']==item['episode']
            assert sha(item['parquet'])==item['parquet_sha256']
            r = refs[item['old_reference']]
            assert r['episode_index']==item['episode'] and sha(r['relation_file'])==r['relation_sha256']
            with np.load(r['relation_file'],allow_pickle=False) as archive:
                expected = archive['teacher_repeat']
            x = centered_unit(field(images,frozen.timeline.causal_clip(item['old_frame'],len(table))))
            error = float(np.abs((x@x.mT).cpu().numpy()-expected).max())
            assert np.isfinite(error) and error<=5e-4,error
            views = None
            if item['endpoints'] is not None:
                descriptions = []
                for cadence in (plan['cadence'],plan['alternative']):
                    pair = []
                    for endpoint in item['endpoints']:
                        indices = tuple(endpoint+offset for offset in cadence)
                        assert min(indices)>=0 and max(indices)==endpoint<item['close']
                        f = field(images,indices)
                        pair.append(readout_relation(f,f)[0].cpu().numpy().astype(np.float64))
                    descriptions.append(np.stack(pair))
                a,b = descriptions
                separation = np.sqrt(np.square(a[1]-a[0]).mean(axis=(1,2)))
                jitter = np.sqrt(np.square(a-b).mean(axis=(2,3))).max(axis=0)
                assert np.isfinite(separation).all() and np.isfinite(jitter).all()
                views = [dict(between=float(x),same_current_cadence_change=float(y),gap=float(x-y),
                              ratio=float(x/y) if y>1e-10 else None) for x,y in zip(separation,jitter,strict=True)]
            rows.append(dict(episode=item['episode'],task=item['task'],endpoints=item['endpoints'],
                             reference_gram_max_error=error,views=views))
            print('H100_SHORT_PHASE',item['episode'],error,views,flush=True)
    assert len(rows)==10 and sum(r['views'] is not None for r in rows)==8
    output = HERE/f"short_phase_{os.environ['SLURM_JOB_ID']}.json"
    assert not output.exists()
    write(output,dict(job=os.environ['SLURM_JOB_ID'],utc=now(),device=torch.cuda.get_device_name(),
                      plan=plan['identity_sha256'],rows=rows,original_plan_file=str(original.PLAN),
                      wall_seconds=time.monotonic()-start,optimizer_updates=0,new_rollouts=0,plus_inputs=0,
                      original_cpu_discrepancy_preserved=True))


if __name__=='__main__':
    run()
