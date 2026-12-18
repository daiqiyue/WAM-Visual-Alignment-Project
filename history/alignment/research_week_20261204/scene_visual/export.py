import json,os,sys
from pathlib import Path
import h5py
import numpy as np
from research_week_20261204.object_relative_grasp.learn import W,read,sha,labels,RangeFile,Trace,prepare_simulator_logging
HERE=Path(__file__).resolve().parent
PREV=W/'scene_registered_demo/CPU_7557722'
def run(t,out):
    assert read(PREV/'verified.json')['eligible_for_visual_fit']
    qualified=read(PREV/f'task_{t}'/'verified.json'); train_ids=qualified['train_ids']; val_ids=qualified['val_ids']
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    spec=labels.checked()['tasks'][str(t)];rec={r['episode']:r for r in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();arrays={};validation={};ordered=None
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for e in train_ids+val_ids:
                ref=rec[e];training=e in train_ids;assert ref['split']==('train' if training else 'validation')
                g=db['data'][ref['raw_demo']];xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                env.reset_from_xml_string(xml);env.set_init_state(g['states'][1])
                names=sorted({a for p in Trace(env).goals for a in p[1:]})
                if ordered is None:ordered=names
                assert names==ordered
                points=np.stack([env.env.object_states_dict[a].get_geom_state()['pos'].copy() for a in names])
                if not training:
                    validation[e]=points.tolist();continue
                raw=g['actions'][:]
                with np.load(labels.ROOT/ref['source_input']) as proof:
                    assert sha(labels.ROOT/ref['source_input'])==ref['source_input_sha256']
                    np.testing.assert_array_equal(raw[proof['raw_frames']],proof['expert_actions'])
                arrays[f'e{e}_cmd']=raw[1:]
                arrays[f'e{e}_pose']=np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]][:len(raw)-1]
                arrays[f'e{e}_points']=points
    finally:env.close()
    np.savez_compressed(dest/'library.npz',**arrays)
    (dest/'validation_labels.json').write_text(json.dumps(validation))
    (dest/'verified.json').write_text(json.dumps(dict(names=names,train_ids=train_ids,val_ids=val_ids,bank=sha(dest/'library.npz'),labels=sha(dest/'validation_labels.json'))))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
