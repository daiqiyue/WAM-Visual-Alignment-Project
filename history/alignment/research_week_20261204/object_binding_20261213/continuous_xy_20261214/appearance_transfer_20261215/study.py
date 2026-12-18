import sys,os,json,zipfile,io,hashlib,csv,gzip
from pathlib import Path
D=Path(__file__).resolve().parent
WR=Path('/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test');IR=WR.parent/'independent_field';JR=WR.parent/'stable_location';SV=D.parents[1]/'site_value_20261214'
sys.path.insert(0,str(IR));import independent as src
from independent import sha,hashes,A,J,NR,orig,Q,Z,W,cam,B,T,cfg,load
def read(n):return src.read(D/n)
def save(n,x):return src.save(D/n,x)
def archive(name):return D/f'xy_{name}.zip'
def frames(t):return archive(f'frames{t}')
def verify(log):
    assert all(sha(k)==v for k,v in log.items())
arms=['original','absolute','equal','stable']
N=128
def cpu():assert os.environ['SLURM_JOB_ID']and not os.environ.get('CUDA_VISIBLE_DEVICES')
