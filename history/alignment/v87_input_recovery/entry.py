"""Require exact zero-action inputs on the allocated GPU, then evaluate once."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from v33.common import ROOT,sha
BASE=ROOT/'alignment/v87_input_recovery'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=[0,1],required=True);a=parser.parse_args()
    p=json.loads((BASE/'recovery_plan.json').read_text())
    assert os.environ['SLURMD_NODENAME']==p['nodes'][str(a.shard)]
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    subprocess.run([sys.executable,'-u','-m','v87_input_recovery.reset_probe'],check=True)
    probe=json.loads((BASE/('probe_'+os.environ['SLURM_JOB_ID']+'.json')).read_text())
    assert probe['all_exact'],'Exact canonical RGB/proprio/simulator preflight failed; no policy execution allowed'
    subprocess.run([sys.executable,'-u','-m','v6.stage'],check=True)
    os.environ['DIT4DIT_ROBOT_DIR']=f'/tmp/researcher_cosmos_{os.environ["SLURM_JOB_ID"]}/robot'
    subprocess.run([sys.executable,'-u','-m','v87_input_recovery.observe_recovery','--shard',str(a.shard)],check=True)

if __name__=='__main__':main()
