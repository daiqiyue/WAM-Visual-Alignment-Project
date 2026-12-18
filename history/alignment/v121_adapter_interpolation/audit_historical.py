"""Independently audit the recorded native endpoint reference, with no model load."""

from collections import Counter
import csv
import os
from pathlib import Path

from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, read


BASE = Path(__file__).resolve().parent


def main():
    proof_path = BASE / 'native_reference_equivalence.json'
    proof = read(proof_path)
    assert proof['tensor_count'] == proof['tensors_exact'] == 336 and proof['exact_case_list']
    protocol = read(ROOT / 'alignment/v110_key_selected_evaluation/evaluation_protocol.json')
    cases = {case['case_id']: case for case in protocol['cases']}
    source = ROOT / 'alignment/v100_native_relation_evaluation/full_results/rollouts.csv'
    assert sha(source) == proof['old_csv_sha256']
    with source.open(newline='') as stream:
        historical = [row for row in csv.DictReader(stream) if row['arm'] == 'none']
    assert len(historical) == len({r['case_id'] for r in historical}) == len(cases) == 140
    model = dict(arm='none',step=5000,sha256=proof['old_5k'])
    outcomes, counts = Counter(), Counter()
    for old in historical:
        case = cases[old['case_id']]
        row = check_trial(Path(old['metadata']).parent,case,model,proof['old_protocol_sha256'],require_v94_observer=False)
        assert all(str(row[k])==old[k] for k in ('success', 'steps', 'metadata_sha256', 'executed_action_array_sha256'))
        outcomes[row['category']] += row['success']
        counts[row['category']] += 1
    result = dict(utc=now(), status='140_saved_native_rollouts_verified', CPU_job=os.environ['SLURM_JOB_ID'],
                  CPU_step=os.environ.get('SLURM_STEP_ID'), source_sha256=sha(source),
                  native_parameter_equivalence_sha256=sha(proof_path), successes=outcomes, trials=counts,
                  pending='verify four native replay hashes on H100 before historical rows can act as candidate control',
                  new_scored_rollouts=0)
    path = BASE / 'historical_audit.json'
    assert not path.exists()
    write(path,result)
    print(result,flush=True)


if __name__ == '__main__':
    main()
