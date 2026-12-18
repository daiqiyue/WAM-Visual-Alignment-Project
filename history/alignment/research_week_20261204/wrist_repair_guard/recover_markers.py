"""Certify complete archived groups whose final marker could not be written."""

import argparse
import os

from .compare import HERE, LOCK, checked, sha, trials, write


def run(groups):
    plan, baseline = checked()
    verified = {}
    for item in groups:
        slot_text, job = item.split(':')
        slot = int(slot_text)
        assert job.isdecimal() and slot not in verified
        archive = HERE/f'GPU_{job}'/'actions.zip'
        evidence = trials([archive])
        assert set(evidence) == set(plan['groups'][slot])
        assert all(row['baseline'] == baseline['cases'][cid]['success'] for cid,row in evidence.items())
        verified[slot] = dict(scoring_job=int(job), archive=str(archive), archive_sha256=sha(archive),
                              cases=plan['groups'][slot], verified_outcomes=len(evidence))
        print('Complete action archive preserved', slot, job, len(evidence), flush=True)
    write(HERE/f'marker_recovery_{os.environ["SLURM_JOB_ID"]}.json',
          dict(lock=sha(LOCK), groups=verified, new_policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='+')
    run(parser.parse_args().groups)
