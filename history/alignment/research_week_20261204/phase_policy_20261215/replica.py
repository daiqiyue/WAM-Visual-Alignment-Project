from templates import *
import numpy as np,random,tempfile,multiprocessing as mp,gc,importlib.util,time
from types import SimpleNamespace
def lock():
    return hashes([D/n for n in ['protocol.md','draw.py','render.sbatch','study.py','templates.py','cases.json']]+[Q/'lab.py',A/'current_contact/snapshot.py',J/'grasp_offset_transfer/visual_fit.py',W/'alignment/v315_raw_camera_probe_recovery/extract.py',W/'alignment/scripts/bind_egl_cuda.py'])
def init():
    global tmp,lab,control,plus,model,info,meta,sims
    from simulator_logging import prepare_simulator_logging
    tmp=tempfile.TemporaryDirectory();out=Path(tmp.name);prepare_simulator_logging(out)
    import lab
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    control=lab.initlib(out/'sim')
    from robosuite.utils.binding_utils import MjSim
    ctor=MjSim.from_xml_string
    def capture(cls,xml):
        a=ctor(xml);a.if_xml=xml;return a
    MjSim.from_xml_string=classmethod(capture)
    info=read('cases.json')['templates'];meta=load(NR/'inputs.json')['tasks'];sims={}
def sensor(src,seed,camera):
    x=src.copy();rng=np.random.default_rng(202612150000+seed)
    p=camera['peak'];im=x[0].astype(float)
    noisy=rng.poisson(im*p/255)*(255/p)+rng.normal(0,camera['read_sd'],im.shape)+rng.normal(0,camera['line_sd'],(128,1,1))
    x[0]=np.rint(noisy).clip(0,255).astype('uint8')
    assert np.array_equal(src[1],x[1]) and not np.array_equal(src[0],x[0])
    return x
def texture(cfg):
    y,x=np.mgrid[0:256,0:256]*(np.pi/128)
    z=sum(np.sin(k*x+l*y+p)/np.sqrt(i+1) for i,(k,l,p)in enumerate(cfg['waves']))
    a,b=np.asarray(cfg['a']),np.asarray(cfg['b'])
    return np.rint(a+(b-a)*(.5+.5*np.tanh(z))[:,:,None]).astype('uint8')
def replica(env,t,a,cfg):
    from robosuite.utils.binding_utils import MjSim,MjRenderContextOffscreen
    from snapshot import DYNAMIC
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    from robosuite import macros
    sign=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    if (t,a)not in sims:
        xml=ET.fromstring(env.sim.if_xml)
        if a=='joint':
            from PIL import Image
            target,=[e for e in xml.findall('./asset/texture')if e.attrib.get('name')==info[t]['table']]
            path=Path(tmp.name)/('table'+t+'.png')
            Image.fromarray(texture(cfg['material'])).save(str(path))
            target.set('file',str(path))
        rep=MjSim.from_xml_string(ET.tostring(xml,encoding='unicode'))
        gl=MjRenderContextOffscreen(rep,device_id=-1);gl.vopt.geomgroup[0]=0;gl.vopt.geomgroup[1]=1
        sims[t,a]=rep,gl
    rep,gl=sims[t,a]
    gl.gl_ctx.make_current()
    m=rep.model._model;n=env.sim.model._model
    import mujoco
    if a=='joint':
        tid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_TEXTURE,info[t]['table'])
        assert tid>=0 and m.tex_width[tid]==m.tex_height[tid]==256
        i=m.tex_adr[tid]
        pixels=texture(cfg['material'])
        m.tex_rgb[i:i+pixels.size]=pixels.ravel()
        mujoco.mjr_uploadTexture(m,gl.con,tid)
    if a=='joint':
        for j,name in enumerate(['light1','light2']):
            q=cfg['lamps'][j]
            i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_LIGHT,name)
            assert i>=0
            u=np.array(q['direction'])
            m.light_dir[i]=u/np.linalg.norm(u)
            m.light_diffuse[i]=q['diffuse']
            m.light_specular[i]=q['specular']
    for k in 'geom_rgba geom_group geom_matid mat_rgba site_rgba site_group body_pos body_quat cam_pos cam_quat'.split():
        getattr(m,k)[:]=getattr(n,k)
    for k in 'body_mass body_inertia body_pos body_quat geom_friction geom_size geom_type geom_contype geom_conaffinity geom_pos geom_quat jnt_type jnt_range actuator_gainprm cam_fovy cam_pos cam_quat names'.split():
        np.testing.assert_array_equal(getattr(m,k),getattr(n,k),err_msg=k)
    assert m.opt.timestep==n.opt.timestep
    if a=='joint':assert any(not np.array_equal(getattr(m,k),getattr(n,k))for k in ('light_dir','light_diffuse','light_specular','light_castshadow'))
    if a=='joint':assert not np.array_equal(m.tex_rgb,n.tex_rgb)
    data=rep.data._data;source=env.sim.data._data
    data.qpos[:]=source.qpos;data.qvel[:]=source.qvel;rep.data.time=env.sim.data.time
    rep.forward()
    for k in DYNAMIC:
        if a=='joint'and k in ('light_xpos','light_xdir'):continue
        getattr(data,k)[:]=getattr(source,k)
    np.testing.assert_array_equal(rep.get_state().flatten(),env.sim.get_state().flatten())
    for k in ('geom_xpos','geom_xmat','cam_xpos','cam_xmat'):np.testing.assert_array_equal(getattr(data,k),getattr(source,k))
    def pair():return np.stack([rep.render(width=128,height=128,camera_name=c,depth=False)[::sign].copy()for c in ['agentview','robot0_eye_in_hand']])
    for _ in range(8):
        imgs=np.stack([pair()for _ in range(4)])
        mae=np.abs(imgs.astype(float)-imgs[2]).mean(axis=(2,3,4)).max()
        if mae<1.5 and min(im.std()for im in imgs[2])>3:break
        print('camera',t,a,mae,[float(z.std())for z in imgs[2]],flush=True)
    else:raise ValueError(('camera repeatability',t,a,mae))
    return imgs[2],float(mae)
