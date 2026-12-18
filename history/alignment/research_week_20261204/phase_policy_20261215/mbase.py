from transfer import *
F=Path(__file__).resolve().parent
assert F==old.J/'phase_policy_20261215'
D0=old.J/'reach_timing_20261215'
def put(n,x):save(F/n,x)
def info(n):return read(F/n)
def table(n,x):write(F/n,x)
def data(n):return rows(F/n)
def ar(n):return npget(F/n)
def code(n):return sha(F/n)
def pack(n,**kw):npz(F/n,**kw)
def verify(n):
    q=info(n)
    for k,v in q['files'].items():assert sha(k)==v,k
    return q
def take(n):return {str(k):sha(k)for k in n}
def local(*files):return take([F/k for k in files])
def jobid():return os.environ['SLURM_JOB_ID']
