"""Run a fresh, no-simulator replay in the allocation's temporary storage."""
from estimand import *
import sys,platform,subprocess,tempfile,shutil,scipy
def select():
    prior=D if (D/'heads.json.gz').exists()else D.parent/'site_value_20261214'
    targets={k:prior/k for k in ['heads.json.gz','kernel.npz','coefficients.json']}
    for original,new in [('dev_controls.csv.gz','previous_controls.csv.gz'),('dev_geo.json.gz','previous_geo.json.gz')]:
        targets[new]=D/new if (D/new).exists()else prior/original
    files=set(read('launch_receipt.json')['locked'])
    files.update(('estimand.py evidence.py geometry.py reproduce.py accuracy.py verify.py mechanism.py score.py audit.py cases.json location_check.json launch_receipt.json library.npz library.json route_lock2.json routes.json.gz labels.json.gz feature_map.json xy_features.zip reproduced.json').split())
    files.update('accept.npz'if i==-1 else f'batch{i:03d}.npz'for i in range(-1,128))
    targets.update({k:D/k for k in sorted(files)})
    return targets
def main():
    cpu()
    deps=select()
    compare='localization.csv.gz location_check.json geometry_arm.csv geometry_task.csv geometry_fold.csv geometry_paired.csv reconstruction.json reference_coordinates.json.gz geometry_sensitivity.csv reset_diagnostic.csv.gz rollouts.csv.gz action_change.csv.gz verification.json geometry_floor.csv.gz geometry_and_action.csv.gz conditional_counts.csv changes.csv control_arm.csv control_fold.csv control_task.csv control_paired.csv success.csv failed_goals.csv terminations.csv joint_strata.csv clean_to_edited.json decomposition.csv main.json audit.json'.split()
    deps.pop('location_check.json')
    assert set(compare).isdisjoint(deps)
    with tempfile.TemporaryDirectory(prefix='xy-metrics-')as t:
        root=Path(t)
        for name,p in deps.items():shutil.copyfile(p,root/name)
        env={k:v for k,v in os.environ.items()if k not in ['PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE']}
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='')
        for stage in ['geometry','accuracy','reproduce','verify','mechanism','score','audit']:
            j=subprocess.run([sys.executable,'-B',stage+'.py'],cwd=t,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print(stage,j.returncode,j.stdout[-1200:]if j.returncode else j.stdout.strip().splitlines()[-1],flush=True)
            j.check_returncode()
        for n in compare:assert hashfile(root/n)==hashfile(n),n
        assert set(p.name for p in root.iterdir())==set(compare)|set(deps)
    receipt=dict(inputs={k:hashfile(p)for k,p in sorted(deps.items())},results={k:hashfile(k)for k in compare},
                 versions=[platform.python_version(),np.__version__,scipy.__version__,platform.machine()])
    put('fresh_replay.json',receipt)
    print('PASS isolated replay',len(compare),'byte-identical files from',len(deps),'inputs')
if __name__=='__main__':main()
