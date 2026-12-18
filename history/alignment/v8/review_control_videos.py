"""CPU-only paired contact sheets; no policy execution or success re-scoring."""
import hashlib
import json
from pathlib import Path

import av
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
MODES = ['warm_baseline', 'augmentation_only', 'memory_consistency']
LABELS = ['Prior no-augmentation control', 'Augmentation only', 'Memory consistency']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    rules_path = BASE / 'evidence/control_video_review_rules.json'
    rules = read(rules_path)
    assert digest({k: v for k, v in rules.items() if k != 'identity_sha256'}) == rules['identity_sha256']
    assert sha(Path(__file__)) == rules['review_source_sha256']
    comparison = read(BASE / 'evidence/reference_comparison.json')
    assert comparison['status'] == 'completed' and comparison['verified_initial_pairs'] == 80
    plan = read(BASE / 'evidence/control2000_plan.json')
    assert plan['identity_sha256'] == rules['control_plan_sha256']
    cases = plan['cases']
    metadata = {}
    folders = {}
    for mode in MODES:
        base = ROOT / 'alignment/v7' if mode == 'warm_baseline' else BASE
        for case in cases:
            folder = base / 'outputs/control2000_attempt0' / mode / 'seed0' / case['suite'] / case['case_id']
            value = read(folder / 'metadata.json')
            assert value['status'] == 'completed'
            metadata[mode, case['case_id']] = value
            folders[mode, case['case_id']] = folder

    chosen = {}
    for case in cases:
        key = case['case_id']
        left = bool(metadata['augmentation_only', key]['success'])
        right = bool(metadata['memory_consistency', key]['success'])
        if left != right:
            chosen.setdefault(key, []).append('all matched-v8 discordant outcomes: ' + ('gain' if right else 'loss'))
    unavailable = []
    for category in sorted({c['category'] for c in cases if c['suite'] == 'plus'}):
        for success in [False, True]:
            candidates = sorted(
                [c for c in cases if c['category'] == category and c['suite'] == 'plus'
                 and all(bool(metadata[m, c['case_id']]['success']) == success for m in MODES)],
                key=lambda c: (c['task_index'], c['case_id']))
            label = f'lowest task index {category}, all3 success={success}'
            if candidates:
                chosen.setdefault(candidates[0]['case_id'], []).append(label)
            else:
                unavailable.append(label)

    selection = dict(status='selected_by_prelocked_rules', rules_sha256=rules['identity_sha256'],
                     cases=chosen, unavailable=unavailable,
                     comparison_source_sha256=sha(BASE / 'evidence/reference_comparison.json'),
                     new_GPU_computation=False, new_rollouts=0, human_reviews=0)
    selection_path = BASE / 'evidence/control_video_review_selection.json'
    if selection_path.exists():
        assert read(selection_path) == selection
    else:
        selection_path.write_text(json.dumps(selection, indent=2) + '\n')
    storage = read(ROOT / 'alignment/v6/storage.json')
    dest = Path(storage['assets_root']) / 'generated_data/alignment/v8/control_video_review'
    dest.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'control_video_review'
    if alias.is_symlink():
        assert alias.resolve() == dest.resolve()
    else:
        assert not alias.exists()
        alias.symlink_to(dest, target_is_directory=True)

    records = []
    steps = rules['steps']
    lookup = {c['case_id']: c for c in cases}
    for key in sorted(chosen):
        fig, axes = plt.subplots(3, len(steps), figsize=(19, 7))
        for index, (mode, label) in enumerate(zip(MODES, LABELS)):
            folder = folders[mode, key]
            video = folder / 'simulator_rollout.mp4'
            meta = metadata[mode, key]
            captures = {}
            with av.open(str(video)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if i in steps:
                        captures[i] = frame.to_ndarray(format='rgb24')
            assert 0 in captures
            for col, step in enumerate(steps):
                ax = axes[index, col]
                ax.axis('off')
                if step in captures:
                    ax.imshow(captures[step])
                else:
                    ax.text(.5, .5, f'Ended at {meta["steps"]} steps', ha='center', va='center', transform=ax.transAxes)
                if index == 0:
                    ax.set_title(f'Before action {step}')
                if col == 0:
                    ax.text(-.03, .5, f'{label}\nSuccess={meta["success"]}', ha='right', va='center', transform=ax.transAxes)
            records.append(dict(case_id=key, mode=mode, simulator_success=meta['success'],
                                total_steps=meta['steps'], captured_steps=sorted(captures),
                                source_video=str(video), source_video_sha256=sha(video)))
        case = lookup[key]
        fig.suptitle(f'{key} | task {case["task_index"]} | {case["category"]}\n'
                     'Exposed development, seed0; paired start, later trajectories may differ', fontsize=12)
        fig.tight_layout()
        fig.savefig(dest / f'{key}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
    result = dict(status='completed', cases=len(chosen), videos=len(records), records=records,
                  rules_sha256=rules['identity_sha256'], new_rollouts=0,
                  new_GPU_computation=False, human_reviews=0)
    (BASE / 'evidence/control_video_contacts.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# V8 paired recorded-video contact sheets', '',
             'Selection follows the prelocked rules. Simulator success is authoritative; no human review is claimed.', '',
             'Blank cells are after termination. Only initial states and RNG rules are paired; later states may diverge.', '']
    for key in sorted(chosen):
        lines += [f'## {key}', '', '; '.join(chosen[key]), '', f'![{key}](control_video_review/{key}.png)', '']
    if unavailable:
        lines += ['Unavailable common-outcome strata: ' + '; '.join(unavailable), '']
    (BASE / 'control_video_gallery.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status='completed', cases=len(chosen), videos=len(records))))


if __name__ == '__main__':
    main()
