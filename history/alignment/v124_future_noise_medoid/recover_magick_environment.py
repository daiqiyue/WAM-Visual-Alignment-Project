"""Recover the fixed Plus shard after its recorded zero-action renderer import error."""

import fcntl
import os
import subprocess
import sys
import time

from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.budget import atomic
from v112_fresh_head_evaluation.budget import Budget

from .development import ASSETS, BASE, EVAL, case_dir, checked, dispatch, location, observe, read, reference, submit


FAILED_JOB = '7191082'
SHARD = 1


def environment():
    magick = ROOT / 'alignment/env_overlay/native/root/usr'
    libraries = magick / 'lib64'
    existing = os.environ.get('LD_LIBRARY_PATH')
    env = dict(LD_LIBRARY_PATH=str(libraries) + (f':{existing}' if existing else ''),
               MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MAGICK_HOME=str(magick),
               MAGICK_CODER_MODULE_PATH=str(libraries / 'ImageMagick-6.9.13/modules-Q16/coders'),
               MAGICK_CONFIGURE_PATH=str(libraries / 'ImageMagick-6'), SBATCH_EXPORT='ALL')
    os.environ.update(env)
    source = ROOT / 'alignment/vendor/LIBERO-plus'
    code = ('import ast,ctypes,sys; from io import BytesIO; import cv2; import numpy as np; '
            'from wand.api import library; assert library.MagickMotionBlurImage; '
            'from wand.image import Image as WandImage; from PIL import Image; from pathlib import Path; '
            'library.MagickMotionBlurImage.argtypes=(ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double); '
            'source=ast.parse(Path(sys.argv[1]).read_text()); '
            'nodes=[n for n in source.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ("MotionImage","motion_blur")]; '
            'assert len(nodes)==2; scope=dict(wandlibrary=library,WandImage=WandImage,BytesIO=BytesIO,cv2=cv2,np=np); '
            'exec(compile(ast.Module(body=nodes,type_ignores=[]),sys.argv[1],"exec"),scope); '
            'image=np.random.default_rng(124).integers(0,256,(256,256,3),dtype=np.uint8); '
            'out=scope["motion_blur"](Image.fromarray(image),1); '
            'assert out.shape==(256,256,3); print(library._name)')
    vendor = source / 'libero/libero/envs/env_wrapper.py'
    check = subprocess.run([sys.executable, '-B', '-c', code, str(vendor)],
                           capture_output=True, text=True, timeout=45)
    assert check.returncode == 0, check.stderr
    library = libraries / 'libMagickWand-6.Q16.so.7.0.1'
    return dict(variables={key: env[key] for key in ('MAGICK_HOME', 'MAGICK_CODER_MODULE_PATH', 'MAGICK_CONFIGURE_PATH')},
                native_library_sha256=sha(library), CPU_actual_vendor_motion_blur=check.stdout.strip().splitlines()[-1])


def repair():
    p, protocol = checked()
    status_path = location(SHARD, FAILED_JOB) / 'status.json'
    s = read(status_path)
    assert observe(FAILED_JOB) == ('FAILED', '1:0')
    assert s['eval_plan_sha256'] == p['identity_sha256'] and s['phase'] == 'scoring'
    assert s['no_outcome_imputed'] and s['status'] == 'infrastructure_error' and not s['results']
    assert 'MagickWand shared library not found' in s['error']
    cases = reference.cases_for_shard(protocol, SHARD)
    first, *remaining = [case_dir(c) for c in cases]
    assert all(not path.exists() for path in remaining)
    preserved = ASSETS / 'infrastructure_attempts' / FAILED_JOB / first.name
    prefix = first if first.exists() else preserved
    assert {f.name for f in prefix.iterdir()} == {'reset.json', 'trial_contract.json'}
    assert read(prefix / 'trial_contract.json')['started_job_id'] == FAILED_JOB
    receipt = dict(utc=now(), job=FAILED_JOB, phase='native_renderer_import_before_first_action',
                   failure_status_sha256=sha(status_path), eval_plan_sha256=p['identity_sha256'],
                   original_case=cases[0]['case_id'], archived_dir=str(preserved), actions=0,
                   artifacts={path.name: sha(path) for path in prefix.iterdir()}, environment=environment(),
                   new_policy_or_cases=False)
    if prefix == first:
        preserved.parent.mkdir(parents=True, exist_ok=True)
        first.rename(preserved)
    key = cases[0]['case_id']
    with Budget(EVAL, ASSETS).locked() as ledger:
        if ledger['active']:
            assert set(ledger['active']) == {key}
            lease = ledger['active'][key]
            assert lease['job'] == FAILED_JOB and lease['unresolved_exception']
            del ledger['active'][key]
            ledger['history'].append(dict(key=key, **lease, reconciled_ns=time.time_ns(),
                                          resolution='failed renderer import, zero actions, raw artifacts archived',
                                          archive=str(preserved)))
            atomic(EVAL / 'budget.json', ledger)
        else:
            assert any(x.get('key') == key and x.get('job') == FAILED_JOB and x.get('archive') == str(preserved)
                       for x in ledger['history'])
    write(EVAL / 'magick_environment_recovery.json', receipt)
    path = EVAL / 'dispatch.json'
    state = read(path)
    original = state['jobs'][-1]
    assert original['job'] == FAILED_JOB and original['shard'] == SHARD
    original['execution_failure'] = receipt['failure_status_sha256']
    node = original['node']
    # Observed clean planning p95 plus conservative all-timeout case cost is under 25 minutes, before startup.
    end = time.monotonic() + 1800
    while time.monotonic() < end:
        retry = submit(['--export=ALL', '--time=01:05:00', '--time-min=00:45:00', '--nodelist=' + node,
                        str(BASE / 'DEVELOPMENT_GPU.sbatch'), str(SHARD)])
        if retry:
            state['jobs'].append(dict(shard=SHARD, job=retry, node=node, execution_only_recovery=True))
            state.update(utc=now(), status='waiting_on_magick_repaired_shard', CPU_job=os.environ['SLURM_JOB_ID'])
            write(path, state)
            write(EVAL / 'magick_environment_recovery.json', dict(receipt, retry_job=retry, state='submitted'))
            print('MAGICK_IMPORT_REPAIRED_RETRY', retry, flush=True)
            return
        time.sleep(25)
    raise RuntimeError('No PACE job slot for the repair in the current controller attempt')


if __name__ == '__main__':
    with (EVAL / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repair()
    dispatch()
