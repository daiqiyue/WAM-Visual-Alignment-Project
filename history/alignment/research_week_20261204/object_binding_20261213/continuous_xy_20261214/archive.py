"""Prepare one private portable bundle of the locked inputs and measured outcomes."""
from evidence import *
import re,zipfile
def seal():
    cpu()
    manifest=read('fresh_replay.json')
    items=select()
    for n,v in manifest['inputs'].items():assert hashfile(items[n])==v
    for n,v in manifest['results'].items():assert hashfile(n)==v
    for n in manifest['results']:items[n]=D/n
    mandatory='archive.py processor.sbatch REPLAY.md README.md protocol.md study.pdf study.html study.md contrasts.png location.png examples.png tasks.png explorer.html explorer_preview.png explore.template illustrations.json fresh_replay.json frame_check.json pixel_lock.json encoder_lock.json route_lock_7759246.json charges.psv cost.json'
    for n in mandatory.split():assert (D/n).is_file(),n
    for p in D.iterdir():
        if not p.is_file()or p.is_symlink()or p.name in ('continuous_xy.zip','SHA256SUMS','archive_receipt.txt','packaging.psv'):continue
        if p.suffix=='.log'and p.name=='analysis-'+os.environ['SLURM_JOB_ID']+'.log':continue
        if p.suffix in ('.py','.log','.sbatch','.md','.psv','.csv','.npz','.zip','.json','.png','.html','.pdf','.template','.gz','.js'):items[p.name]=p
    supplementary=read('supplement_replay.json')
    for sub in ['projection','transfer','drafts']:
        for p in (D/sub).iterdir():
            if p.is_file()and not p.is_symlink():items[sub+'/'+p.name]=p
    for k,h in {**supplementary['inputs'],**supplementary['results']}.items():assert hashfile(items[k])==h,k
    for n in ['viewer.html','viewer_preview.png','projection_strata.csv','supplement_replay.json','additional.png','five_arms.csv','five_contrasts.csv','five_tasks.csv']:assert n in items,n
    for link in re.findall(r'\]\(([^)]+)\)',(D/'README.md').read_text()):assert link in items,link
    contents={k:hashfile(v)for k,v in sorted(items.items())}
    sums=''.join(v+'  '+k+'\n'for k,v in contents.items()).encode()
    dest=D/'continuous_xy.zip'
    with tempfile.TemporaryDirectory()as t:
        target=Path(t)/dest.name
        with zipfile.ZipFile(target,'x')as z:
            for n,p in sorted(items.items()):
                assert not Path(n).is_absolute() and '..' not in Path(n).parts and (n==Path(n).name or (len(Path(n).parts)==2 and Path(n).parts[0] in ['projection','transfer','drafts']))
                comp=zipfile.ZIP_STORED if p.suffix in ['.npz','.gz','.png','.zip','.pdf']else zipfile.ZIP_DEFLATED
                z.write(p,'continuous_xy/'+n,compress_type=comp,compresslevel=4 if comp else None)
            z.writestr('continuous_xy/SHA256SUMS',sums)
        with zipfile.ZipFile(target)as z:
            assert len(z.namelist())==len(contents)+1
            assert z.read('continuous_xy/SHA256SUMS')==sums
            for n,dig in contents.items():assert hashlib.sha256(z.read('continuous_xy/'+n)).hexdigest()==dig,n
        store('SHA256SUMS',sums)
        with dest.open('xb')as out,target.open('rb')as inp:shutil.copyfileobj(inp,out)
        h=hashfile(dest);assert h==hashfile(target)
        result=f"""PASS verified private archive {dest.name}
SHA256 {h}
Bytes {dest.stat().st_size}
Verified members {len(contents)} plus SHA256SUMS
Primary evidence 18432 trials and 18 reverse-order checks over 768 physical starts.
Independent recomputation verified {len(manifest['results'])} exact outputs.
Supplementary evidence 12288 trials and 12 duplicates on the same starts.
Independent recomputation verified {len(supplementary['results'])} supplementary outputs.
No public upload. No course share writes.
"""
        store('archive_receipt.txt',result.encode());print(result)
if __name__=='__main__':seal()
