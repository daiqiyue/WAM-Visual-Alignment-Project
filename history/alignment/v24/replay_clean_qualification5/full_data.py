"""Pinned MuJoCo2.3.7 official C mj_copyData, including cached derived state.

The installed Python bindings omit this C API. The header and shared library
are bound by the qualification plan; no package or model is modified.
"""
import ctypes
from pathlib import Path
import numpy as np

DATA_FIELDS = ['qpos','qvel','qacc','qacc_warmstart','act','ctrl','qfrc_applied',
    'xfrc_applied','mocap_pos','mocap_quat','userdata','sensordata','xpos','xquat',
    'xmat','xipos','ximat','geom_xpos','geom_xmat','site_xpos','site_xmat',
    'cam_xpos','cam_xmat','light_xpos','light_xdir','qfrc_constraint','qfrc_actuator',
    'actuator_force','cvel','cacc']
MODEL_FIELDS = ['body_parentid','body_mass','body_inertia','body_ipos','body_iquat',
    'body_pos','body_quat','body_mocapid','jnt_type','jnt_bodyid','jnt_qposadr',
    'jnt_dofadr','jnt_pos','jnt_axis','jnt_range','jnt_limited','jnt_stiffness',
    'dof_bodyid','dof_jntid','dof_parentid','dof_armature','dof_damping','dof_frictionloss',
    'geom_type','geom_bodyid','geom_contype','geom_conaffinity','geom_condim',
    'geom_size','geom_pos','geom_quat','geom_friction','geom_solmix','geom_solref',
    'geom_solimp','geom_margin','geom_gap','cam_bodyid','cam_pos','cam_quat',
    'cam_fovy','cam_mode','cam_targetbodyid','actuator_trnid','actuator_ctrlrange',
    'actuator_gear','actuator_gainprm','actuator_biasprm','actuator_dynprm']
COUNTS = ['nq','nv','nu','na','nbody','njnt','ngeom','nsite','ncam','nlight',
          'ntendon','nuserdata','nsensordata','nstack']


def snapshot(data):
    return dict(time=float(data.time),ncon=int(data.ncon),nefc=int(data.nefc),
                arrays={n:np.array(getattr(data,n),copy=True) for n in DATA_FIELDS})


def exact_snapshot(data, saved):
    return (float(data.time)==saved['time'] and int(data.ncon)==saved['ncon']
            and int(data.nefc)==saved['nefc']
            and all(np.array_equal(getattr(data,n),v) for n,v in saved['arrays'].items()))


def physics_equal(source, destination):
    import mujoco
    checks={n:getattr(source,n)==getattr(destination,n) for n in COUNTS}
    checks.update({n:np.array_equal(getattr(source,n),getattr(destination,n)) for n in MODEL_FIELDS})
    for n in ['timestep','integrator','solver','cone','jacobian','iterations','tolerance','impratio','gravity','wind']:
        checks['opt.'+n]=np.array_equal(getattr(source.opt,n),getattr(destination.opt,n))
    for tag,count in [('BODY','nbody'),('JOINT','njnt'),('GEOM','ngeom'),('SITE','nsite'),('CAMERA','ncam')]:
        typ=getattr(mujoco.mjtObj,'mjOBJ_'+tag)
        checks['names.'+tag]=([mujoco.mj_id2name(source,typ,i) for i in range(getattr(source,count))]
                             ==[mujoco.mj_id2name(destination,typ,i) for i in range(getattr(destination,count))])
    return {k:bool(v) for k,v in checks.items()}


def copy_full_data(source_model, source_data, destination_data):
    import mujoco
    assert mujoco.__version__=='2.3.7'
    assert source_data.nbuffer==destination_data.nbuffer
    assert source_data.nstack==destination_data.nstack
    library=Path(mujoco.__file__).parent/'libmujoco.so.2.3.7'
    native=ctypes.CDLL(str(library))
    function=native.mj_copyData
    function.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    function.restype=ctypes.c_void_p
    before=snapshot(source_data)
    result=function(int(destination_data._address),int(source_model._address),int(source_data._address))
    assert result==int(destination_data._address)
    assert exact_snapshot(destination_data,before)
    assert exact_snapshot(source_data,before)
    return dict(official_C_mj_copyData=True,all_checked_cached_fields_exact=True,
                source_unchanged=True,source_time=before['time'],ncon=before['ncon'])
