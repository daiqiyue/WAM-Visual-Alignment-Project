"""Fixed validation readout using archived clean low-dimensional observations."""
import csv,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import os,sys,random,h5py
from research_week_20261204.object_relative_grasp.learn import labels,RangeFile,prepare_simulator_logging
from scipy.special import softmax,logsumexp
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def initial_hands(spec,s,expected,out):
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    result={}
    with RangeFile(spec['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as db:
        for r in spec['records']:
            e=r['episode']
            if e not in s['val_ids']:continue
            assert r['split']=='validation'
            g=db['data'][r['raw_demo']]
            xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
            xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
            random.seed(7);np.random.seed(7)
            env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7);env.reset();env.reset_from_xml_string(xml);s0,s1=g['states'][:2]
                env.set_init_state(s0);env.step(g['actions'][0].tolist());obs=env.set_init_state(s1)
                env.robots[0].controller.update(force=True)
                hand=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
                assert sha256(hand.tobytes()).hexdigest()==expected[e]
                result[e]=hand
            finally:env.close()
    return result

def main(outdir):
    visual=HERE.parent/'scene_visual';fit=HERE/'GPU_7559001';p=fit/'validation_rank_points.json'
    assert sha(p)==read(fit/'verified.json')['assets'][str(p)]
    rank=read(p);v=visual/'GPU_7557977/validation_predictions.json'
    assert sha(v)==read(v.parent/'verified.json')['assets'][str(v)]
    base=read(v);spec=read(HERE.parents[1]/'v318_original_grasp_events/plan.json')['tasks']
    gold=HERE.parent/'scene_factor_audit/CPU_7558484'
    assert sha(gold/'cases.csv')==read(gold/'verified.json')['cases']
    with (gold/'cases.csv').open() as f:match={(int(r['episode']),r['arm']):int(r['source']) for r in csv.DictReader(f)}
    rows=[]
    for t in range(10):
        d=visual/'bank_7557976'/f'task_{t}';s=read(d/'verified.json')
        expected={r['episode']:r['initial'][3] for r in map(json.loads,(gold/f'task_{t}'/'audit.jsonl').read_text().splitlines()) if r['arm']=='visual_visual'}
        simhands=initial_hands(spec[str(t)],s,expected,outdir)
        truth=d/'validation_labels.json';bank=d/'library.npz'
        assert sha(truth)==s['labels'] and sha(bank)==s['bank']
        tru=read(truth);ids=np.array(s['train_ids'])
        with np.load(bank) as z:
            hands=np.stack([z[f'e{i}_pose'][0,:6] for i in ids])
            points=np.stack([z[f'e{i}_points'] for i in ids])
        ref=points-hands[:,None,:3]
        for e in s['val_ids']:
            hand=simhands[e];assert e not in ids
            rot=(Rotation.from_rotvec(hand[3:6])*Rotation.from_rotvec(hands[:,3:6]).inv()).magnitude()
            def distances(x):
                return ((np.asarray(x)-hand[:3]-ref)**2).sum(2).mean(1)+(.1*rot)**2
            g=distances(tru[str(e)])
            assert ids[g.argmin()]==match[e,'true_visual']
            order=np.sort(g);temp=max(order[2]-order[0],.0025**2)
            teacher=softmax(-g/temp)
            for a in ('base','rank','shuffled'):
                z=distances(base[str(e)]['dino'] if a=='base' else rank[str(e)][a])
                chosen=z.argmin();original=match[e,'visual_visual']
                if a=='base':assert ids[chosen]==original
                logits=-z/temp
                rows.append(dict(task=t,episode=e,arm=a,chosen=int(ids[chosen]),oracle=int(ids[g.argmin()]),
                        agrees=int(chosen==g.argmin()),changed=int(ids[chosen]!=original),
                        cross_entropy=float(logsumexp(logits)-teacher@logits),oracle_rank=int((z<z[g.argmin()]).sum())+1))
    assert len(rows)==210
    out=outdir/'heldout_rank.csv'
    with out.open('x') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    summary={}
    for a in ('base','rank','shuffled'):
        q=[r for r in rows if r['arm']==a]
        summary[a]=dict(episodes=len(q),agrees=sum(r['agrees'] for r in q),changed=sum(r['changed'] for r in q),
            mean_cross_entropy=np.mean([r['cross_entropy'] for r in q]),mean_oracle_rank=np.mean([r['oracle_rank'] for r in q]))
    (outdir/'heldout_rank.json').write_text(json.dumps(dict(rows=sha(out),summary=summary,
        note='All 70 proper and oracle reference selections from the physical validation exactly recovered. No outcome used.'),indent=2))
    print(summary)
if __name__=='__main__':main(Path(sys.argv[1]))
