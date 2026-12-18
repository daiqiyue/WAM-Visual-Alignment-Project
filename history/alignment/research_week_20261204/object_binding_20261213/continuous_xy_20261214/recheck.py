"""Re-run supplementary analysis from raw controls in an isolated working tree."""
from evidence import *
def recheck():
    cpu()
    files='assay.py mixture.js synthetic.js blend_plan.md estimand.py geometry.py reproduce.py verify.py routes.json.gz reference_coordinates.json.gz reconstruction.json library.json library.npz ready.json labels.json.gz fresh_replay.json localization.csv.gz rollouts.csv.gz feature_map.json xy_features.zip'.split()
    sources={n:D/n for n in files}
    original=select()
    for n in ('heads.json.gz','kernel.npz','coefficients.json'):sources[n]=original[n]
    expected='projected.json.gz projection_lock.json blend_geometry.csv.gz blend_summary.csv blend_pairs.csv blend.json'.split()
    for arm in ['projection','transfer']:
        for n in ['worker.py','driver.sbatch','assess.py','freeze.py','plan.md','lock.json','ready.json','proposals.json.gz']+[f'record{i:02d}.npz'for i in range(32)]:
            path=f'{arm}/{n}';sources[path]=D/path
        for n in 'task.csv trials.csv.gz audit.json results.csv'.split():expected.append(arm+'/'+n)
    assert not (set(expected)&set(sources))
    with tempfile.TemporaryDirectory(prefix='extra-xy-replay-')as tmp:
        target=Path(tmp)
        for k,p in sources.items():
            dest=target/k;dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,dest)
        env={k:v for k,v in os.environ.items()if k not in ['PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE']}
        env.update(PYTHONPATH=tmp,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='')
        for step in ['assay.py','transfer/assess.py','projection/assess.py']:
            subprocess.run([sys.executable,'-B',step],cwd=tmp,env=env,check=True)
        for k in expected:assert hashfile(target/k)==hashfile(k),k
    put('supplement_replay.json',dict(inputs={k:hashfile(p)for k,p in sources.items()},results={k:hashfile(k)for k in expected}))
    print('PASS isolated supplementary replay',len(expected),len(sources))
if __name__=='__main__':recheck()
