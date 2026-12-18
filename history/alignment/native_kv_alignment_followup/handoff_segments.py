"""Replace only this experiment's unstarted long job with the admitted runner."""

from datetime import datetime,timezone
import subprocess

from .common import BASE,ROOT,done,read,sha,write


def control(*args):
    return subprocess.check_output(['scontrol',*args],text=True).strip()


def submit(*args):
    job = subprocess.check_output(['sbatch','--parsable',*map(str,args)],text=True).strip().split(';')[0]
    assert job.isdecimal()
    return job


def main():
    admission = read(BASE/'segmentation/admission.json')
    done(admission['cpu_job'])
    assert admission['status'] == 'completed'
    p = read(BASE/'segmented_plan.json')
    assert admission['plan'] == p['identity_sha256']
    for path,value in p['sources'].items():
        assert sha(ROOT/path) == value,path
    original = read(BASE/'submission.json')
    assert original['main'] == '7260526' and original['final_audit'] == '7260527'
    state = control('show','job','7260526','-o')
    assert 'JobState=PENDING' in state and 'Reason=JobHeldUser' in state and 'RunTime=00:00:00' in state
    assert 'JobState=PENDING' in control('show','job','7260527','-o')
    assert 'JobState=PENDING' in control('show','job',original['evaluation_dispatch'],'-o')
    output = BASE/'segmentation/actual_handoff.json'
    assert not output.exists()
    write(BASE/'segmentation/original_submission.json',original)
    gpu = submit('--hold','--dependency=afterok:'+admission['cpu_job'],'--kill-on-invalid-dep=yes',
                 '--exclude=compute-node,compute-node',BASE/'SEGMENT_GPU.sbatch')
    report = dict(utc=datetime.now(timezone.utc).isoformat(),admission=admission['cpu_job'],
                  original_main='7260526',original_final_audit='7260527',main=gpu,
                  plan=p['identity_sha256'],status='new_main_held_before_handoff')
    write(output,report)
    final = submit('--dependency=afterok:'+gpu,'--kill-on-invalid-dep=yes',BASE/'SEGMENT_CPU.sbatch','final')
    report['final_audit'] = final
    write(output,report)
    control('update','JobId='+original['evaluation_dispatch'],'Dependency=afterok:'+final)
    assert 'afterok:'+final in control('show','job',original['evaluation_dispatch'],'-o')
    # Both superseded jobs are still pending: no partial optimizer work is lost.
    subprocess.run(['scancel','7260526','7260527'],check=True)
    report['old_unstarted_jobs_cancelled'] = True
    write(output,report)
    coe = subprocess.run(['scontrol','update','JobId='+gpu,'Partition=coe-gpu','QOS=coe-ice'],
                         text=True,capture_output=True)
    report['coe_transfer'] = dict(returncode=coe.returncode,stdout=coe.stdout,stderr=coe.stderr)
    current = dict(original,main=gpu,final_audit=final,segmented_admission=admission['cpu_job'],
                   original_single_main='7260526',original_single_final_audit='7260527',
                   execution_plan=str(BASE/'segmented_plan.json'))
    write(BASE/'submission.json',current)
    control('release',gpu)
    report['status'] = 'replacement_released'
    report['live_main'] = control('show','job',gpu,'-o')
    report['live_evaluation_dependency'] = control('show','job',original['evaluation_dispatch'],'-o')
    write(output,report)
    print('SEGMENTED_MAIN_RELEASED',gpu,'FINAL_AUDIT',final,'EVALUATION_DISPATCH',original['evaluation_dispatch'],flush=True)


if __name__ == '__main__':
    main()
