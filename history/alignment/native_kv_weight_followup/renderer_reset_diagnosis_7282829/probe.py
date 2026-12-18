"""Capture scene/GL metadata after the unmodified reset probe saves an image.

The callback only reads the current environment; it does not create another
render, sample RNG, change model parameters, or relax the original assertion.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[2]
ATTRIBUTES = (
    'cam_pos', 'cam_quat', 'cam_fovy', 'cam_ipd', 'cam_mat0',
    'light_pos', 'light_dir', 'light_diffuse', 'light_specular', 'light_ambient',
    'geom_pos', 'geom_quat', 'geom_rgba', 'geom_matid',
    'mat_rgba', 'mat_texid', 'mat_texrepeat', 'mat_texuniform',
    'mat_shininess', 'mat_reflectance', 'mesh_vert', 'mesh_normal',
    'mesh_texcoord', 'mesh_face', 'mesh_faceadr', 'mesh_vertnum',
    'mesh_facenum', 'tex_rgb', 'tex_data', 'tex_height', 'tex_width', 'tex_adr',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--label', choices=('a', 'b', 'c', 'd'), required=True)
    label = args.parse_args().label
    assert os.environ.get('SLURM_JOB_ID', '').isdecimal()
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    allocation = live_allocation()
    import numpy as np
    import torch
    from v94_parallel_predictive_evaluation import reset_probe
    from v121_adapter_interpolation import evaluation as reference
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    _, protocol = reference.checked()
    science = json.loads((BASE / 'segmented_plan.json').read_text())
    assert all(sha(ROOT / path) == value for path, value in science['sources'].items())
    assert protocol['identity_sha256'] == json.loads((BASE / 'development/plan.json').read_text())['protocol']
    out = HERE / ('GPU_' + os.environ['SLURM_JOB_ID']) / label
    out.mkdir(parents=True)
    records = []
    original_save = np.savez_compressed

    def capture_saved_reset(path, *values, **arrays):
        result = original_save(path, *values, **arrays)
        frame = inspect.currentframe().f_back
        if frame.f_code is not reset_probe.run.__code__:
            return result
        env = frame.f_locals['env']
        metadata = dict(case_id=frame.f_locals['cid'], repeat=frame.f_locals['repeat'],
                        observation_path=str(path), scene_arrays={})
        model = env.sim.model
        for name in ATTRIBUTES:
            try:
                array = np.asarray(getattr(model, name))
                if array.dtype.hasobject:
                    raise TypeError('object dtype')
                item = dict(dtype=str(array.dtype), shape=list(array.shape),
                            nbytes=array.nbytes,
                            sha256=hashlib.sha256(array.tobytes()).hexdigest())
                if array.nbytes <= 8192:
                    item['values'] = array.tolist()
                metadata['scene_arrays'][name] = item
            except (AttributeError, TypeError, ValueError) as error:
                metadata['scene_arrays'][name] = dict(unavailable=str(error))
        for name in ('vis.quality.shadowsize', 'vis.quality.offsamples',
                     'vis.headlight.ambient', 'vis.headlight.diffuse', 'vis.headlight.specular'):
            try:
                value = model
                for part in name.split('.'):
                    value = getattr(value, part)
                metadata[name] = np.asarray(value).tolist()
            except (AttributeError, TypeError, ValueError) as error:
                metadata[name] = dict(unavailable=str(error))
        for name, candidate in [('compiled', model), ('source', getattr(env, 'model', None))]:
            try:
                xml = candidate.get_xml()
                if isinstance(xml, bytes):
                    xml = xml.decode()
                if not isinstance(xml, str):
                    raise TypeError('XML unavailable')
                xml_path = out / f'scene_{len(records):02d}_{name}.xml'
                xml_path.write_text(xml)
                metadata[name + '_xml'] = dict(path=str(xml_path), sha256=sha(xml_path))
            except Exception as error:
                metadata[name + '_xml'] = dict(unavailable=repr(error))
        try:
            from OpenGL import GL
            metadata['OpenGL'] = {}
            for name in ('GL_VENDOR', 'GL_RENDERER', 'GL_VERSION', 'GL_SHADING_LANGUAGE_VERSION'):
                value = GL.glGetString(getattr(GL, name))
                metadata['OpenGL'][name] = value.decode() if isinstance(value, bytes) else value
            for name in ('GL_SAMPLES', 'GL_SAMPLE_BUFFERS', 'GL_DEPTH_BITS'):
                metadata['OpenGL'][name] = int(GL.glGetIntegerv(getattr(GL, name)))
        except Exception as error:
            metadata['OpenGL_unavailable'] = repr(error)
        records.append(metadata)
        save(out / 'captured_scenes.json', records)
        return result

    python_random_before = hashlib.sha256(repr(random.getstate()).encode()).hexdigest()
    error, canonical_pass = None, False
    try:
        with patch.object(np, 'savez_compressed', capture_saved_reset):
            completed = reset_probe.run(out / 'reset', protocol)
        canonical_pass = completed['all_four_exact']
    except AssertionError as exception:
        if 'Canonical renderer reset mismatch' not in str(exception):
            raise
        error = traceback.format_exc()
    finally:
        assert all(sha(ROOT / path) == value for path, value in science['sources'].items())
    summary = dict(label=label, actual_allocation=allocation,
                   PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'),
                   python_hash_sentinel=hash('canonical-render-diagnostic'),
                   python_random_before_sha256=python_random_before,
                   python_random_state_sha256=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                   canonical_four_reset_passed=canonical_pass,
                   expected_reset_mismatch=error, actual_saved_reset_samples=len(records),
                   explicit_zero_policy_warmup_steps=10 * len(records),
                   original_probe_source_sha256=sha(Path(reset_probe.__file__)),
                   diagnostic_source_sha256=sha(Path(__file__)),
                   original_scientific_sources_unchanged=len(science['sources']),
                   policy_models_loaded=0, learned_policy_actions=0,
                   scored_rollouts=0, optimizer_updates=0,
                   optional_scene_fields_record_unavailable_individually=True)
    save(out / 'summary.json', summary)
    print(json.dumps(dict(label=label, canonical_four_reset_passed=canonical_pass,
                          saved_samples=len(records), policy_models_loaded=0)))


if __name__ == '__main__':
    main()
