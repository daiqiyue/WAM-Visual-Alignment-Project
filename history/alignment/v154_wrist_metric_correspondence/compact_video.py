"""Compress saved rollout video only, preserving native frames passed to policy inference."""

from functools import partial

import imageio.v2 as imageio

from v125_plus_glass_replay.production_renderer import checked, render_server


def write_video(path, frames, fps):
    params=['-vf','scale=384:192:flags=area','-preset','fast','-crf','31','-threads','2']
    assert fps==20 and frames and frames[0].shape==(256,512,3)
    with imageio.get_writer(str(path),fps=fps,codec='libx264',quality=None,macro_block_size=1,ffmpeg_params=params) as writer:
        for frame in frames:
            writer.append_data(frame)


def render_compact(pipe,suite,root,mode,contract):
    import bind_egl_cuda

    native=bind_egl_cuda.bind_egl_to_current_cuda

    def bind(directory):
        result=native(directory)
        import run_diagnostic

        run_diagnostic.mp4=write_video
        if suite=='plus':
            import evaluate_plus

            evaluate_plus.mp4=write_video
        return result

    bind_egl_cuda.bind_egl_to_current_cuda=bind
    try:
        return render_server(pipe,suite,root,mode,contract)
    finally:
        bind_egl_cuda.bind_egl_to_current_cuda=native


def score_cases(*args,contract,**kwargs):
    import cosmos_eval_shard

    checked(contract)
    native=cosmos_eval_shard.render_server
    cosmos_eval_shard.render_server=partial(render_compact,contract=str(contract))
    try:
        return cosmos_eval_shard.score_cases(*args,**kwargs)
    finally:
        cosmos_eval_shard.render_server=native
