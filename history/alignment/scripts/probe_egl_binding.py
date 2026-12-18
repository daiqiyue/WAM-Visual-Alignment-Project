"""Small synthetic rendering smoke; no robot policy or benchmark test data."""
import json
import os
from pathlib import Path
import time

import numpy as np

from bind_egl_cuda import bind_egl_to_current_cuda


def render_synthetic_smoke(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    import mujoco
    from robosuite.renderers.context.egl_context import EGLGLContext
    start=time.perf_counter();context=EGLGLContext(256,256);context.make_current()
    model=mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="256" offheight="256"/></visual><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1"/><geom type="box" size=".2 .2 .2" pos="0 0 .2" rgba="1 0 0 1"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera);camera.distance=2.;camera.azimuth=90;camera.elevation=-30
    scene=mujoco.MjvScene(model,maxgeom=1000);options=mujoco.MjvOption()
    mujoco.mjv_updateScene(model,data,options,None,camera,mujoco.mjtCatBit.mjCAT_ALL,scene)
    renderer=mujoco.MjrContext(model,mujoco.mjtFontScale.mjFONTSCALE_100)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN,renderer)
    viewport=mujoco.MjrRect(0,0,256,256);rgb=np.empty((256,256,3),dtype=np.uint8)
    for _ in range(5):mujoco.mjr_render(viewport,scene,renderer);mujoco.mjr_readPixels(rgb,None,viewport,renderer)
    assert rgb.max()>rgb.min() and np.isfinite(rgb).all()
    np.save(out/'synthetic_rgb.npy',rgb)
    report={'passed':True,'render_context_and5frames_seconds':time.perf_counter()-start}
    renderer.free();context.free()
    return report


def main():
    out=Path('alignment/evidence')/('egl-binding-'+os.environ['SLURM_JOB_ID']+os.environ.get('PROBE_DEVICE_TAG',''));out.mkdir(exist_ok=True)
    started=time.perf_counter();report=bind_egl_to_current_cuda(out);print(json.dumps(report),flush=True)
    report.update(render_synthetic_smoke(out));report['total_seconds']=time.perf_counter()-started
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
