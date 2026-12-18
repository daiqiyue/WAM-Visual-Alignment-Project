"""Audit registration activation against camera settings after broad policy scoring."""

from collections import Counter
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write

from . import broad


def run():
    source = broad.HERE / 'broad_result.json'
    report = read(source)
    assert report['lock'] == sha(broad.LOCK) and report['new_rollouts'] == 140 and report['plus_training_inputs'] == 0
    frames = {row['case']: read(Path(row['receipt']))['first'] for row in report['rows']}
    settings = {}
    for row in report['rows']:
        if row['category'] != 'Clean':
            continue
        external = frames[row['case']]['camera_settings']['agentview']
        assert settings.setdefault(row['task'], external) == external
    assert set(settings) == set(range(10))
    results, details = {}, []
    for row in report['rows']:
        external = frames[row['case']]['camera_settings']['agentview']
        shifted = external != settings[row['task']]
        applied = row['decision']['applied']
        advantage = row['success'] - row['router']
        group = results.setdefault(row['category'], Counter())
        group.update(cases=1, camera_changed=int(shifted), triggered=int(applied), triggered_with_unchanged_camera=int(applied and not shifted),
                     retrieval_route=int(row['choice'] == 'retrieval'), unchanged_router_actions=int(not applied),
                     gained=int(advantage > 0), lost=int(advantage < 0))
        if not applied:
            assert advantage == 0
        details.append(dict(case=row['case'], category=row['category'], camera_changed=shifted, choice=row['choice'],
                            applied=applied, reason=row['decision']['reason'], net_vs_router=advantage))
    write(broad.HERE / 'broad_diagnostics.json', dict(source=sha(source), cases=details, per_category=results,
                                                       labels_used_at_inference=False, plus_training_inputs=0))
    print({key: dict(value) for key, value in results.items()}, flush=True)


if __name__ == '__main__':
    run()
