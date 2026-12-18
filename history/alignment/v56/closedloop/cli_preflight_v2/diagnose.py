"""Keep import stacks and real child output; no GPU/model or trial started."""
import json
import os
from pathlib import Path
import subprocess
import time
from v33.common import ROOT, now, sha, write
from v56.closedloop.prepare import pipeline_plan

BASE = Path(__file__).resolve().parent


def main():
    pipeline = pipeline_plan()
    code = "import faulthandler,runpy,sys;faulthandler.dump_traceback_later(60,repeat=True);sys.argv=['v56.closedloop.evaluate','--help'];runpy.run_module('v56.closedloop.evaluate',run_name='__main__')"
    argv = [str(ROOT / 'phase1/envs/models/bin/python'), '-u', '-c', code]
    started = time.monotonic()
    write(BASE / 'status.json', dict(status='running_import_diagnosis', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], argv=argv))
    with (BASE / 'child_output.log').open('w') as output:
        child = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        write(BASE / 'child_handle.json', dict(pid=child.pid, node=os.environ['SLURM_JOB_NODELIST'], CPU_job=os.environ['SLURM_JOB_ID'], argv=argv))
        try:
            result = child.wait(timeout=900)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
            write(BASE / 'status.json', dict(status='failed_import_timeout_after900s_child_terminated', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], output='child_output.log'))
            raise
    output = (BASE / 'child_output.log').read_text()
    value = dict(status='completed_CPU_import_diagnosis' if result == 0 else 'failed_CPU_import',
                 utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], child_returncode=result,
                 elapsed_import_seconds=time.monotonic() - started,
                 evaluation_execution_plan_sha256=pipeline['identity_sha256'], child_output_sha256=sha(BASE / 'child_output.log'),
                 no_GPU_computation=True, no_model_recovery_or_rollouts=True)
    if result == 0:
        assert 'uniform_attention' in output and 'motion_attention' in output
    write(BASE / 'result.json', value); write(BASE / 'status.json', value)
    assert result == 0, output[-3000:]
    print(json.dumps(value))


if __name__ == '__main__':
    main()
