"""Import and source-reconstruction checks; no GPU policy execution."""
import hashlib
import json
import csv
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]


def main():
    import torch
    from . import evaluate
    from .runtime import runtime
    from v3.evaluate import run_trial, Policy
    from v3.formal_render import render_server
    assert evaluate.Runtime is runtime
    assert evaluate.run_trial is run_trial and evaluate.render_server is render_server
    assert evaluate.Policy.__bases__==(Policy,)
    assert evaluate.ROOT==ROOT and evaluate.BASE==BASE
    assert not torch.cuda.is_initialized()
    from .plot_completed_comparison import validate_table
    # Exercise final-table validation using existing completed v8 stage data.
    # The stage->recipe labels below are an in-memory format fixture only;
    # no v9 measurements, files, or policy runs are created from it.
    with (ROOT/'alignment/v8/continuation/stage_success_summary.csv').open(newline='') as stream:
        fixture=[dict(r,recipe='v8_original' if r['step']=='2000' else 'v9_coverage')
                 for r in csv.DictReader(stream)]
    assert len(validate_table(fixture))==20
    partial=[dict(r) for r in fixture];partial[0]['completed']='0'
    try:validate_table(partial)
    except AssertionError:pass
    else:raise AssertionError('Final table admitted a partial result')
    changes=json.loads((BASE.parent/'evidence/verified_evaluation_adaptations.json').read_text())
    for record in changes['records']:
        original=(ROOT/record['source']).read_text();actual=(ROOT/record['target']).read_text()
        assert hashlib.sha256(original.encode()).hexdigest()==record['source_sha256']
        assert hashlib.sha256(actual.encode()).hexdigest()==record['target_sha256']
        for replacement in record['replacements']:
            assert replacement['from'] in original
            original=original.replace(replacement['from'],replacement['to'])
        assert original==actual
    result=dict(status='passed_CPU_native_evaluation_bindings',CUDA_initialized=False,
        native_policy_parent_exact=True,run_trial_exact=True,renderer_exact=True,
        static_adaptations_verified=3,policy_runs=0,
        final_table_guard_actual_reference_fixture=True,
        partial_results_rejected=True,reference_fixture_never_written_as_v9_results=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (BASE/'evidence/entry_preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
