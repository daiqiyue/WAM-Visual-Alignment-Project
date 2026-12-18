from core import *
F=Path(__file__).resolve().parent
assert F==old.J/'reach_timing_20261215'
def put(n,x):save(F/n,x)
def get0(n):return read(F/n)
def table(n,x):write(F/n,x)
def csv0(n):return rows(F/n)
def ar0(n):return npget(F/n)
def code(n):return sha(F/n)
def current():return [str(F/k)for k in ('tools0.py','run.sbatch','build.py')]
def verify(n):
    q=get0(n);valid(q)
    return q
def take(n):return {str(k):sha(k)for k in n}
def slurm():return os.environ['SLURM_JOB_ID']
