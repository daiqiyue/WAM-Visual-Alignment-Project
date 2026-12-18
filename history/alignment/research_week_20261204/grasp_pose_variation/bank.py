"""Read initial movable-object body quaternions from the original clean demonstrations."""
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.scene_visual.export import HERE as VISUAL
from research_week_20261204.grasp_aware_retrieval.selection import donor_annotations, read, sha

HERE = Path(__file__).resolve().parent


def run(task, out):
    dest = out / f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    split, library = load(task)
    library = {b['e']: b for b in library}
    schedule = donor_annotations(task, split['names'], list(library.values()))
    roles, = {tuple(sorted(p)) for p in schedule.values()}
    names = split['names']
    val_file = VISUAL/'bank_7557976'/f'task_{task}/validation_labels.json'
    assert sha(val_file) == split['labels']
    val = read(val_file)
    spec = labels.checked()['tasks'][str(task)]
    sources = {r['episode']:r for r in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    output = []
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for e in split['train_ids']+split['val_ids']:
                record = sources[e]
                train = e in library
                assert record['split'] == ('train' if train else 'validation')
                demo = db['data'][record['raw_demo']]
                xml = demo.attrs['model_file']
                if isinstance(xml,bytes):
                    xml = xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()))
                env.set_init_state(demo['states'][1])
                expected = library[e]['points'] if train else np.asarray(val[str(e)])
                episode = {}
                for i in roles:
                    obj = env.env.object_states_dict[names[i]]
                    assert obj.object_state_type=='object' and not obj.is_fixture
                    body = obj.get_geom_state()
                    np.testing.assert_array_equal(body['pos'],expected[i])
                    q = body['quat'].copy()
                    assert abs(np.linalg.norm(q)-1)<1e-8
                    # MuJoCo body_xquat is wxyz; record xyzw for scipy.
                    episode[names[i]] = q[[1,2,3,0]].tolist()
                output.append(dict(task=task,episode=e,split=record['split'],pose_xyzw=episode))
    finally:
        env.close()
    (dest/'labels.json').write_text(json.dumps(output))
    print('verified initial orientation',task,len(output),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
