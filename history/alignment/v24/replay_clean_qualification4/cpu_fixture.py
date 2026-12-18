"""Small CPU contact-state fixture: full copy, source unchanged and no aliasing."""
import argparse
import json
import resource
from pathlib import Path


def fixture():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    import mujoco
    import numpy as np
    from .full_data import physics_equal,copy_full_data,snapshot,exact_snapshot,DATA_FIELDS
    xml='''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
    <camera name="camera" pos="0 -2 1"/><body name="ball" pos="0 0 .05"><freejoint name="free"/>
    <geom name="ballgeom" type="sphere" size=".1" rgba="COLOR"/><site name="center"/></body></worldbody></mujoco>'''
    source=mujoco.MjModel.from_xml_string(xml.replace('COLOR','1 0 0 1'))
    target=mujoco.MjModel.from_xml_string(xml.replace('COLOR','0 0 1 1'))
    checks=physics_equal(source,target);assert all(checks.values())
    a,b=mujoco.MjData(source),mujoco.MjData(target)
    a.qvel[:]=np.arange(source.nv)*.01;mujoco.mj_forward(source,a)
    a.qacc_warmstart[:]=np.arange(source.nv)+.31
    assert a.ncon>0 and a.nefc>0
    original=snapshot(a);proof=copy_full_data(source,a,b)
    assert exact_snapshot(b,original)
    b.qpos[0]+=.1;b.xpos[1,0]+=.2;b.qacc_warmstart[0]+=.3
    assert exact_snapshot(a,original) and not exact_snapshot(b,original)
    return dict(passed=True,model_physics_checks=len(checks),copied_data_fields=len(DATA_FIELDS),
        contact_state_exercised=True,constraint_rows=int(a.nefc),source_unchanged_after_copy_and_destination_mutation=True,
        no_source_destination_array_aliasing=True,Python_mj_copyData_available=hasattr(mujoco,'mj_copyData'),
        installed_version=mujoco.__version__,C_copy_proof=proof,GPU_compute=0,robot_rollouts=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output');a=p.parse_args();value=fixture()
    if a.output:
        with Path(a.output).open('x') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))
