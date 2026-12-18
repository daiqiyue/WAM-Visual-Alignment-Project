"""Check action-level agreement gating on already measured frozen policy proposals."""

from pathlib import Path

import numpy as np

from v33.common import sha, write
from v472_joint_geometric_readout import compare


ROOT = Path(__file__).resolve().parent


def agreement(native, external, wrist, joint):
    x,y = (p[:4,:3]-native[:4,:3] for p in (external,wrist))
    dot = float(np.sum(x*y))
    grip = all(np.array_equal(p[:,6],native[:,6]) for p in (external,wrist,joint))
    # All four are deployable forward predictions from the same current observation.
    # Strongly discordant camera corrections leave the complete native plan intact.
    return bool(dot > 0 and grip),dot,grip


def measure(native, external, wrist, joint, clean):
    use,dot,grip = agreement(native,external,wrist,joint)
    acted = joint if use else native
    common = native.copy()
    x,y = external[:,:3]-native[:,:3],wrist[:,:3]-native[:,:3]
    common[:,:3] += np.where(x*y>0,np.sign(x)*np.minimum(abs(x),abs(y)),0.)
    outputs = dict(native=native, joint=joint, agreement_veto=acted, shared_translation=common)
    errors = {}
    for name,value in outputs.items():
        xyz = np.sqrt(np.mean((value[:4,:3]-clean[:4,:3])**2))
        disagreements = np.count_nonzero((value[:,6]>=.5) != (clean[:,6]>=.5))
        errors[name] = dict(xyz_error=float(xyz), grip=int(disagreements))
    return dict(active=use, camera_pose_dot=dot, gripper_agrees=grip, errors=errors)


def summary(rows, control):
    rows = [row[control] for row in rows]
    scores = {}
    for name in rows[0]['errors']:
        x = np.asarray([r['errors'][name]['xyz_error'] for r in rows])
        y = np.asarray([r['errors']['native']['xyz_error'] for r in rows])
        scores[name] = dict(mean_xyz_rms=float(x.mean()), wins=int((x<y).sum()), losses=int((x>y).sum()),
                            grip_disagreements=sum(r['errors'][name]['grip'] for r in rows))
    return dict(n=len(rows),active=sum(r['active'] for r in rows),scores=scores)


def run():
    docs,sources = compare.arm_data()
    archive = compare.probe.read(compare.analyze.ARCHIVE)['rows']
    harder = set(compare.probe.read(compare.analyze.HISTORY)['synopsis']['Background Textures']['failed_all'])
    assert len(harder)==23 and len(archive)==80
    rows,held = [],[]
    block = compare.block
    sources.update({str(f):sha(f) for f in (Path(__file__),compare.analyze.ARCHIVE,compare.analyze.HISTORY)})
    for key,old in archive.items():
        j,x,y = (docs[name]['rows'][key] for name in ('joint','external','wrist'))
        assert all(j[k] == x[k] == y[k] for k in ('task','seed','physics','instruction','lead'))
        baseline=block(j,'native')
        assert baseline.tolist() == x['blocks']['native'] == y['blocks']['native'] == old['blocks']['ood']
        label=np.asarray(old['blocks']['clean'],dtype=np.float64)
        case=key.rsplit(':',1)[0]
        rows.append(dict(case=case,task=j['task'],lead=j['lead'],hard=case in harder,
                         **{arm:measure(baseline,block(x,arm),block(y,arm),block(j,arm),label)
                            for arm in ('task_region','shifted_region')}))
    aligned={name:{r['episode']:r for r in doc['held']} for name,doc in docs.items()}
    for key,j in aligned['joint'].items():
        x,y = (aligned[name][key] for name in ('external','wrist'))
        assert all(j[k]==x[k]==y[k] for k in ('task','frame','seed','demonstrated'))
        baseline=block(j,'native')
        assert baseline.tolist()==x['blocks']['native']==y['blocks']['native']
        label=np.asarray(j['demonstrated'],dtype=np.float64)
        held.append(dict(episode=key,task=j['task'],
                         **{arm:measure(baseline,block(x,arm),block(y,arm),block(j,arm),label)
                            for arm in ('task_region','shifted_region')}))
    assert len(held)==20
    totals = {'clean':{arm:summary(held,arm) for arm in ('task_region','shifted_region')}}
    for lead in (32,16):
        group = [r for r in rows if r['lead']==lead]
        assert len(group)==40 and sum(r['hard'] for r in group)==23
        totals[lead] = {name:{arm:summary(sub,arm) for arm in ('task_region','shifted_region')}
                        for name,sub in (('all',group),('shared_failures',[r for r in group if r['hard']]))}
    out=ROOT/'verified.json'
    assert not out.exists()
    write(out,dict(sources=sources,rows=rows,held=held,summary=totals, fitting_inputs_from_plus=0,
                   method='Fixed positive dot product of the two view corrections and native grip agreement.',
                   new_rollouts=0,optimizer_updates=0,live_policy=False))
    for t,data in totals.items():
        print('JOINT_ACTION_AGREEMENT',t,data,flush=True)


if __name__ == '__main__':
    run()
