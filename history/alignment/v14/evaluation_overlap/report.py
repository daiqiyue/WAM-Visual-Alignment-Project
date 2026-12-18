"""Keep the exact120-case audit/statistics with the amended weight-binding view."""
import json
from .common import HERE, execution_view, protocol


def main():
    from v14.evaluation import report as legacy
    legacy.HERE=HERE
    legacy.selected_plan=lambda:execution_view(require_all=True)
    legacy.main()
    path=HERE/'summary.json';raw=path.read_bytes()
    (HERE/'native_report_before_scheduling_annotation.json').write_bytes(raw)
    value=json.loads(raw)
    value['scheduling_amendment_sha256']=protocol()['identity_sha256']
    value['checkpoint_binding']='Per-model actual2000 hash and completed CPU admission bound before its first rollout; all training immutable'
    path.write_text(json.dumps(value,indent=2)+'\n')
    with (HERE/'report.md').open('a') as stream:
        stream.write('\nScheduling amendment only: model-ready evaluation overlaps remaining frozen training. Each actual2000 hash and CPU certificate were bound before its first rollout. All40 cases,120 trials, policy, renderer and statistics remain unchanged.\n')


if __name__=='__main__':main()
