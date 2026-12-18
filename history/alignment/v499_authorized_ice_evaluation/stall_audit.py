"""Run the original shard audit with platform-portable displacement verification."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import sha, write

from . import stall_progress as readback


def main(jobs):
    from v490_closed_stall_noise import evaluate as evaluator

    plan, protocol = evaluator.checked()
    native = evaluator.prior.raw_roster()
    observed = {}

    def validate(folder, result, case, model, actual_protocol):
        evaluator.validate_native(folder,result,case,model,actual_protocol)
        cid = case['case_id']
        assert cid not in observed and actual_protocol['identity_sha256']==protocol['identity_sha256']
        shard = plan['cases'].index(cid)//20
        job = jobs[shard-1]
        fields = {key:result[key] for key in ('case_id','steps','success')}
        proof = readback.check(case,fields,dict(job=job,shard=shard),plan,native[cid])
        observed[cid] = proof
        return proof['active_steps']

    with patch.object(evaluator,'validate',validate):
        evaluator.audit(jobs)
    score = evaluator.ROOT/'verified_plus.json'
    assert len(observed)==120 and score.is_file()
    output = Path(__file__).resolve().parent/'stall_portable_audit_receipt.json'
    assert not output.exists()
    write(output,dict(jobs=jobs,verified_score=str(score),verified_score_sha256=sha(score),plan=plan['identity_sha256'],
                      audited_cases=len(observed),rounded_displacements=sum(row['rounded_displacements'] for row in observed.values()),
                      max_displacement_delta=max(row['max_displacement_readback_delta'] for row in observed.values()),
                      preserved_exact_trigger_decisions=True))
    print('PORTABLE_STALL_AUDIT_ACCEPTED',len(observed),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('jobs',nargs=6)
    main(cli.parse_args().jobs)
