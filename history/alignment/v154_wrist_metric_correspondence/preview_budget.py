"""Measure compact full-length rollout video storage on a fixed historical case sample."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

import av
import imageio_ffmpeg

from v33.common import ROOT, digest, now, sha, write


BASE=Path(__file__).resolve().parent
PAIR=ROOT/'alignment/v129_motion_correspondence/development/verified_paired_10k_clean20_plus120.json'
REPORT=BASE/'video_size_evidence.json'


def properties(path):
    with av.open(str(path)) as source:
        stream=source.streams.video[0]
        frames=sum(1 for _ in source.decode(stream))
        return dict(frames=frames,fps=float(stream.average_rate),width=stream.width,height=stream.height,bytes=path.stat().st_size,
                    allocated=path.stat().st_blocks*512)


def siblings(path):
    """Count all of the independent per-case artefacts except the archival video."""
    return sum(item.stat().st_blocks*512 for item in path.parent.iterdir() if item.is_file() and item!=path)


def run():
    assert not REPORT.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    data=json.loads(PAIR.read_text())
    assert data['complete_protocol'] and len(data['rows'])==140
    groups=('Clean','Light Conditions','Background Textures','Sensor Noise')
    chosen={k:sorted((r for r in data['rows'] if r['category']==k),key=lambda r:digest(['v154_preview_budget',r['case_id']]))[:5]
            for k in groups}
    assert all(len(v)==5 for v in chosen.values())
    executable=imageio_ffmpeg.get_ffmpeg_exe()
    history=sum(siblings(Path(r['candidate_video'])) for r in data['rows'])
    rows=[]
    with tempfile.TemporaryDirectory(prefix='researcher_v154_video_budget_') as folder:
        for category in groups:
            for item in chosen[category]:
                source=Path(item['candidate_video'])
                dst=Path(folder)/f"{item['case_id']}.mp4"
                prior=properties(source)
                args=[executable,'-nostdin','-loglevel','error','-threads','2','-i',str(source),
                      '-vf','scale=384:192:flags=area','-an','-c:v','libx264','-preset','fast','-crf','31','-threads','2',str(dst)]
                subprocess.run(args,check=True,timeout=90)
                compact=properties(dst)
                assert compact['frames']==prior['frames']==item['candidate_steps']
                assert compact['fps']==prior['fps']==20 and (compact['width'],compact['height'])==(384,192)
                rows.append(dict(case=item['case_id'],category=category,source_sha256=sha(source),original=prior,
                                 compact=compact,artifact_overhead=siblings(source)))
                print('VIDEO_BYTES',item['case_id'],prior['bytes'],compact['bytes'],flush=True)
    assert len(rows)==20
    projected=sum(sum(r['category']==cat for r in data['rows'])*max(r['compact']['allocated'] for r in rows if r['category']==cat)
                  for cat in groups)
    pad=24_000_000
    write(REPORT,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],source_sha256=sha(PAIR),records=rows,
                     preservation='all archived frames at existing fps, views resized only for disk; policy input unaffected',
                     historical_case_nonvideo_allocated_bytes=history,projected_using_largest_each_sampled_category_bytes=projected,
                     additional_margin_bytes=pad,combined_eval_forecast_bytes=projected+history+pad,
                     new_rollouts=0,new_checkpoint_writes=0,shared_storage_writes=0,original_video_files_unchanged=True))


if __name__=='__main__':
    run()
