"""Release feedback with independently replaceable held-object and receiver observations."""
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.placement_settle.control import norm_cap


def rollout(env,obs,pose,donor,shift,registered,targets,trace_class,estimate_error):
    sensor = trace_class(env)
    actions = []
    finished = False
    contact = {}
    events = {}
    eligible = {}
    for e in registered:
        role='/'.join(e['goal'])
        m=targets[role]
        if not m['supported']:
            continue
        k=e['release']-1
        assert k not in events and donor['cmd'][k,6]<0
        i=sensor.names.index(sensor.subject_bodies[e['subject']])
        events[k]=(e,i,np.asarray(m['median_xyz']))
        contact[i]=[]

    def sample():
        sensor.samples.clear()
        sensor.record(env,None)
        values=sensor.samples[-1][1]
        for i,x in contact.items():
            x.append(values[i]==3)
            del x[:-4]

    def step(value):
        nonlocal obs,finished
        actions.append(value.copy())
        obs,_,done,_=env.step(value.tolist())
        sample()
        finished=bool(done or env.check_success() or len(actions)>=520)

    def error(event, desired):
        return position(env,event['target'])+desired-position(env,event['subject'])

    sample()
    packet_origin=0
    for k in range(len(donor['cmd'])):
        reseat = False
        if k in events:
            e,i,desired=events[k]
            history=contact[i]
            if len(history)==4 and history[-1] and sum(history)>=3:
                info=dict(goal=e['goal'],source_step=k,physical_step=len(actions),
                          before=error(e,desired).tolist(),closed_steps=0,opened=False,loss=False)
                eligible[k]=info
                start=pose(obs)
                r=donor['pose'][k]
                fixed=Rotation.from_rotvec(r[3:6])
                stopped=None
                for _ in range(4):
                    hand=pose(obs)
                    if stopped is None and not contact[i][-1]:
                        stopped=hand
                        info['loss']=True
                    if stopped is not None:
                        xyz=stopped[:3]
                        rotation=Rotation.from_rotvec(stopped[3:6])
                    else:
                        correction=estimate_error(env,e,desired,hand)
                        info.setdefault('feedback',[]).append(correction.tolist())
                        target=hand[:3]+correction
                        xyz=start[:3]+norm_cap(target-start[:3],.05)
                        rotation=fixed
                    rot=(rotation*Rotation.from_rotvec(hand[3:6]).inv()).as_rotvec()
                    control=np.r_[np.clip(.25*np.r_[(xyz-hand[:3])/.05,rot/.5],-.4,.4),1.]
                    for _ in range(4):
                        step(control)
                        info['closed_steps']+=1
                        if finished:
                            break
                    if finished:
                        break
                reseat=True
                info['after']=error(e,desired).tolist()
                info['bilateral_before_open']=bool(contact[i][-1])
                if finished:
                    info['terminal_before_open']=bool(env.check_success())
                    break
        if k%8==0 or reseat:
            packet=commands(donor,shift,pose(obs),k)
            packet[:,6]=np.where(packet[:,6]<.5,1,-1)
            packet_origin=k
        value=packet[k-packet_origin]
        if k in eligible:
            assert value[6]==-1
            eligible[k]['opened']=True
        step(value)
        if finished:
            break
    assert len(actions)>0
    goals={ '/'.join(g):bool(env.env._eval_predicate(g)) for g in sensor.goals}
    return np.stack(actions),int(env.check_success()),eligible,goals
