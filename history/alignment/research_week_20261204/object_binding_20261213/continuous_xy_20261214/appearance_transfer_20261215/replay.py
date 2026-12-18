"""Replay byte-stable analyses in an empty CPU scratch directory on the original BLAS build."""
from estimand import *
import subprocess,tempfile,sys,shutil
def inputs():
    expected=read('route_lock2.json')
    files={n:D/n for n in ('estimand.py geometry.py reproduce.py verify_pair.py statistics_new.py audit.py metric.py cases.json library.json library.npz routes.json.gz labels.json.gz feature_map.json xy_features.zip ready.json route_lock2.json reproduced.json execution_lock.json accept.npz swap/assess.py swap/driver.sbatch swap/freeze.py swap/plan.md swap/worker.py swap/ready.json swap/proposals.json.gz swap/lock.json').split()}
    for n in ['heads.json.gz','coefficients.json','kernel.npz']:
        path=D/n if (D/n).is_file()else D.parents[1]/'site_value_20261214'/n
        files[n]=path
        assert hashfile(path)==next(v for k,v in expected.items() if Path(k).name==n)
    for j in range(32):
        for n in (f'batch{j:03d}.npz',f'swap/record{j:02d}.npz'):files[n]=D/n
    return files
def run():
    cpu()
    src=inputs()
    results='reconstruction.json reference_coordinates.json.gz geometry_arm.csv geometry_task.csv geometry_fold.csv geometry_paired.csv localization.csv.gz location_check.json rollouts.csv.gz action_change.csv.gz verification.json by_block.csv by_task.csv findings.json contrasts.csv swap/trials.csv.gz swap/gaps.csv swap/matching.csv swap/matching_summary.csv swap/audit.json wrist_check.json wrist_summary.csv wrist_metric.csv audit.json'.split()
    assert set(results).isdisjoint(src)
    with tempfile.TemporaryDirectory(prefix='new-appearance-check-')as path:
        out=Path(path)
        (out/'swap').mkdir()
        for k,p in src.items():shutil.copyfile(p,out/k)
        env={**os.environ,'PYTHONPATH':str(out),'PYTHONHASHSEED':'0','PYTHONNOUSERSITE':'1','CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        env.pop('PYTHONHOME',None)
        env.pop('PYTHONOPTIMIZE',None)
        for stage in ('geometry.py','reproduce.py','verify_pair.py','statistics_new.py','swap/assess.py','metric.py','audit.py'):
            subprocess.run([sys.executable,'-B',stage],check=True,env=env,cwd=out)
        for item in results:assert hashfile(out/item)==hashfile(item),item
        for key,p in src.items():assert hashfile(p)==hashfile(out/key),key
        put('replay.json',dict(inputs={k:hashfile(p)for k,p in src.items()},outputs={k:hashfile(k)for k in results},python=sys.version,numpy=np.__version__))
        print('PASS clean replay',len(src),'inputs',len(results),'outputs')
if __name__=='__main__':run()
