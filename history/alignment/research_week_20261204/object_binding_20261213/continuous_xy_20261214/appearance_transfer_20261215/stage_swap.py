from pathlib import Path
D=Path.cwd()
X=D.parent/'projection'
driver=(X/'driver.sbatch').read_text().replace('xy-proj','ap-swap').replace('continuous_xy_20261214','continuous_xy_20261214/appearance_transfer_20261215').replace('projection','swap')
(D/'swap/driver.sbatch').write_text(driver)
s=(X/'worker.py').read_text().replace("D/'projection'","D/'swap'")
s=s.replace('    k=int(os.environ','''    assert sha(D/'routes.json.gz')==v['routes']
    k=int(os.environ''')
(D/'swap/worker.py').write_text(s)
src=(X/'assess.py').read_text()
core=src[src.index('def assess():'):src.index('def score(')].replace('projection','swap').replace('projected','exchanged')
source=(D/'swap/assess.py').read_text().replace('# SECTION',core)
(D/'swap/assess.py').write_text(source)
compile(source,'swap/assess.py','exec')
compile((D/'swap/worker.py').read_text(),'worker.py','exec')
print('passed parse')

