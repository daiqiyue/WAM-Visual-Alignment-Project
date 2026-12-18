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
        if a=='texture':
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
    if a=='texture':
        tid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_TEXTURE,info[t]['table'])
        assert tid>=0 and m.tex_width[tid]==m.tex_height[tid]==256
        i=m.tex_adr[tid]
        pixels=texture(cfg['material'])
        m.tex_rgb[i:i+pixels.size]=pixels.ravel()
        mujoco.mjr_uploadTexture(m,gl.con,tid)
    if a=='light':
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
    if a=='light':assert any(not np.array_equal(getattr(m,k),getattr(n,k))for k in ('light_dir','light_diffuse','light_specular','light_castshadow'))
    if a=='texture':assert not np.array_equal(m.tex_rgb,n.tex_rgb)
    data=rep.data._data;source=env.sim.data._data
    data.qpos[:]=source.qpos;data.qvel[:]=source.qvel;rep.data.time=env.sim.data.time
    rep.forward()
    for k in DYNAMIC:
        if a=='light'and k in ('light_xpos','light_xdir'):continue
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
def collect(row):
    if 'control'not in globals():init()
    print('begin',row,flush=True)
    t=str(row['t']);s=info[t];seed=row['seed'];pilot=seed%1000==0
    env,obs,s0=lab.start(dict(s,seed=seed),control)
    try:
        initial=lab.state(env);v=lab.pose(obs);y=np.stack([env.env.object_states_dict[k].get_geom_state()['pos'].copy()for k in meta[t]['names']])
        cfg=make((seed%1000)//4)
        assert cfg==read("cases.json")["configs"][(seed%1000)//4]
        samples=[replica(env,t,a,cfg)for a in families[:3]]
        raw=[x for x,_ in samples];raw.append(sensor(raw[0],seed,cfg['camera']))
        if pilot:np.testing.assert_array_equal(raw[3],sensor(raw[0],seed,cfg['camera']))
        x=np.stack(raw)[:,:,::-1,::-1].copy()
        assert x.shape==(4,2,128,128,3)and x.dtype==np.uint8
        keys=[lab.digest(im)for im in x];assert len(set(keys))==4
        assert lab.state(env)==initial
        b=io.BytesIO()
        np.savez_compressed(b,seed=seed,t=int(t),initial=initial,reset=s0,pose=v,truth=y,block=cfg["block"],texture_sha=lab.digest(texture(cfg["material"])),image=keys,repeat=[n for _,n in samples],
                            delta=np.abs(x[1:].astype(float)-x[0]).mean(axis=(2,3,4)),rgb=x,job=os.environ['SLURM_JOB_ID'],contract=sha(D/'pixel_lock.json'))
        return str(seed)+'.npz',b.getvalue()
    finally:
        env.close();gc.collect()
def main():
    cpu()
    assert lock()==read('pixel_lock.json') and roster()==read('cases.json')
    assert sys.argv[1]in ('pilot','full')
    pilot=sys.argv[1]=='pilot'
    allow=T if pilot else [T[int(os.environ['SLURM_ARRAY_TASK_ID'])]]
    rows=[r for r in read('cases.json')['cases']if r['t']in allow and (r['seed']%1000==0)==pilot]
    keys={str(r['seed'])+'.npz':r['t'] for r in rows}
    seen=set()
    for t in allow:
        if not frames(t).exists():
            assert pilot
            with zipfile.ZipFile(frames(t),'x'):pass
        with zipfile.ZipFile(frames(t))as z:
            assert not z.testzip()and len(set(z.namelist()))==len(z.namelist())
            for k in z.namelist():
                with np.load(io.BytesIO(z.read(k)))as h:
                    assert int(h['t'])==t and str(h['contract'])==sha(D/'pixel_lock.json')
                if k in keys:
                    assert keys[k]==t;seen.add(k)
            if not pilot:assert str(1215040000+t*1000)+'.npz'in z.namelist()
    tasks=[r for r in rows if str(r['seed'])+'.npz'not in seen]
    print('drawing',len(tasks),flush=True)
    if tasks:
        with mp.get_context('spawn').Pool(6 if pilot else 7)as pool:
            for k,b in pool.imap_unordered(collect,tasks):
                assert k not in seen and k in keys
                with zipfile.ZipFile(frames(keys[k]),'a')as z:z.writestr(k,b)
                seen.add(k);print('saved',len(seen),k,flush=True)
    assert seen==set(keys)
    for t in allow:print('complete',t,sha(frames(t)))
if __name__=='__main__':
    if sys.argv[1]=='pin':save('pixel_lock.json',lock())
    else:main()
