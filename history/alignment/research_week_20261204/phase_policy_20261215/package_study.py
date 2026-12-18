from mbase import *
import re,reproduce,check_intervals
def main():
    check()
    for n in ['layout_v2','layout','custom_statistics','combo_statistics','plus_statistics','risk','custom_audit','combo_audit','plus_audit']:
        verify(n+'.json')
    assert '[−14.58, 18.80]'in(F/'README.md').read_text()
    for name in ['README.md','GUIDE.md','sensitivity.md']:
        for n in re.findall(r'\]\(([^()]+)\)',(F/name).read_text()):
            assert n in ['results.zip','compute.json'] or (F/n).is_file(),n
    assert [{k:str(v)for k,v in row.items()}for row in check_intervals.go()]==data('sensitivity.csv')
    rows=list(csv.DictReader(io.StringIO((F/'jobs.psv').read_text()),delimiter='|'))
    ids={r['JobIDRaw']for r in rows}
    assert len(ids)==len(rows)
    assert all(r['JobName']=='ol-mean'and r['State'].split()[0]in ('COMPLETED','CANCELLED','FAILED')for r in rows)
    assert all((F/('log-'+r['JobIDRaw']+'.txt')).exists()for r in rows if int(r['AllocCPUS'])),[r['JobID']for r in rows if int(r['AllocCPUS'])and not(F/('log-'+r['JobIDRaw']+'.txt')).exists()]
    cpus=sum(int(r['ElapsedRaw'])*int(r['AllocCPUS'])for r in rows)
    gpu=[r for r in rows if 'gres/gpu='in r['AllocTRES']]
    assert len(gpu)==1 and 'gres/gpu:h100=1'in gpu[0]['AllocTRES']
    sec=int(gpu[0]['ElapsedRaw'])
    allocated=[r for r in rows if int(r['AllocCPUS'])]
    compute=dict(through='Numerical checks, manuscript revision and visual proof. Packaging and project registration excluded. Includes unsuccessful allocations. Prior controller and input preparation costs excluded.',charged_allocations=len(allocated),allocation_states=dict(Counter(r['State'].split()[0]for r in allocated)),cpu_core_seconds=cpus,cpu_core_hours=cpus/3600,gpu_seconds=sec,gpu_hours=sec/3600,accelerator='H100',gpu_job=gpu[0]['JobID'],case_storage='Personal project only')
    put('compute.json',compute)
    arrays=sorted(F.glob('*.npz'))
    def manifest(paths):return ''.join(code(k)+'  '+k.name+'\n'for k in paths)
    put('motion_SHA256SUMS',manifest(arrays))
    small={'combo_policy.npz','primitives.npz','site_input.npz','plus_input.npz','combo_vision.npz','motion_SHA256SUMS'}
    def include(k):
        if k.name.startswith('log-'):return k.stem[4:]in ids
        if k.name in ('receipt.json','report_initial.md','paper.pdf','paper.html','paper.txt','layout.json'):return False
        return k.name in small or k.suffix in {'.csv','.py','.sbatch','.md','.psv','.txt','.html','.pdf','.png','.svg','.json'}
    files=sorted(k for k in F.iterdir()if k.is_file()and include(k))
    assert not any(re.search(rb'hf_[a-zA-Z0-9]{20,}|Bearer [a-zA-Z0-9]{8,}',k.read_bytes())for k in files if k.suffix in {'.txt','.py','.sbatch'})
    put('SHA256SUMS',manifest(files))
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=4)as z:
        for k in files+[F/'SHA256SUMS']:z.write(k,k.name)
    candidate=b.getvalue()
    p=reproduce.verify(io.BytesIO(candidate))
    assert p['steps']==5984787 and p['manifest']==code('SHA256SUMS')
    put('results.zip',candidate)
    assert reproduce.verify(F/'results.zip')==p
    receipt=dict(study=code('object_locations.pdf'),archive=code('results.zip'),bytes=len(candidate),job=job(),arrays=len(arrays),motion_manifest=code('motion_SHA256SUMS'),**p)
    put('receipt.json',receipt)
    print('PASS',compute,receipt)
if __name__=='__main__':main()