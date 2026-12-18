"""Materialize a fresh directory with only staged inputs. Verify every numerical output."""
from support import *
import subprocess,sys,tempfile,shutil,platform,scipy
def verify():
    cpu()
    deps=set(read('train_inputs.json'))|set(read('eval_inputs.json'))|set(read('lock.json'))|set('lock.json supplement.md test.py external.py budget.py analysis.py distribution.py audit.py verify.py'.split())
    results='coefficients.json training_scores.json.gz kernel.npz trained.json fixed_predictions.json.gz full.csv sites.csv full_summary.json calls.json.gz paired_edges.csv.gz panel.csv.gz panel_summary.json risk_bounds.csv.gz bounds.json validation_geometry.csv.gz dev_geometry.csv.gz geometry.json validation_endpoint_masks.json.gz dev_endpoint_masks.json.gz validation_endpoints.csv.gz dev_endpoints.csv.gz endpoints.json motion_pairs.csv specificity.csv.gz matched.json audit.json'.split()
    f=D/'weight_features.zip'
    if not f.exists():f=D.parent/'personal_archives_20261214'/f.name
    assert sha(f)==read('sources.json')[f.name]
    assert not deps.intersection(results)
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,machine=platform.machine())
    print('packages',env)
    with tempfile.TemporaryDirectory(prefix='sv-replay-')as tmp:
        target=Path(tmp)
        for n in deps:shutil.copyfile(D/n,target/n)
        shutil.copyfile(f,target/f.name)
        for script in ['fit','test','external','budget','analysis','distribution','audit']:
            out=subprocess.run([sys.executable,'-B',script+'.py'],cwd=target,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            print(script,out.returncode,out.stdout[-120:] if not out.returncode else out.stdout[-1000:])
            out.check_returncode()
        for n in results:assert sha(target/n)==sha(n),n
        assert set(x.name for x in target.iterdir())==deps|set(results)|{f.name}
        save('replay.json',dict(versions=env,inputs={k:sha(k)for k in sorted(deps)},results={k:sha(k)for k in results},features=sha(f)))
        print('PASS byte-identical',len(results),'files from',len(deps)+1,'inputs')
if __name__=='__main__':verify()
