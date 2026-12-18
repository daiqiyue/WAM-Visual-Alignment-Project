"""CPU import and static-adaptation checks; no simulator/model execution."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]


def main():
    from . import evaluate, analyze_control, compare_stages, prepare_evaluation
    from v8.evaluate import runtime
    from v3.evaluate import run_trial
    from v3.formal_render import render_server
    import torch
    assert not torch.cuda.is_initialized()
    assert evaluate.BASE == BASE and analyze_control.BASE == BASE
    assert analyze_control.ROOT == ROOT and compare_stages.PARENT == BASE.parent
    assert prepare_evaluation.ROOT == ROOT
    assert evaluate.Runtime is runtime
    assert evaluate.run_trial is run_trial and evaluate.render_server is render_server
    manifest = json.loads((BASE / 'evidence/verified_helper_adaptations.json').read_text())
    for record in manifest['records']:
        source = ROOT / record['source']
        target = ROOT / record['target']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == record['source_sha256']
        text = source.read_text()
        for change in record['replacements']:
            assert change['from'] in text
            text = text.replace(change['from'], change['to'])
        assert target.read_text() == text
        assert hashlib.sha256(target.read_bytes()).hexdigest() == record['target_sha256']
    result = dict(status='passed', CUDA_initialized=False, native_runtime_binding_exact=True,
                  native_renderer_and_trial_functions_exact=True, isolated_output_namespace=True,
                  verified_static_adaptations=len(manifest['records']), new_rollouts=0,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (BASE / 'evidence/entry_preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
