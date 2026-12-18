"""Fixed frames from every paired development video; no policy execution."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EVAL = HERE.parents[1] / 'evaluation'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_plan():
    plan = read(HERE / 'plan.json')
    core = {k: v for k, v in plan.items() if k != 'identity_sha256'}
    assert hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest() == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert len(plan['cases']) == 40 and len({c['case_id'] for c in plan['cases']}) == 40
    return plan


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def video_frames(row, requested):
    import imageio.v2 as imageio
    reader = imageio.get_reader(row['video'])
    try:
        count = reader.count_frames()
        assert count == int(row['steps'])
        result = {}
        for index in requested + [count - 1]:
            if index < count:
                value = reader.get_data(index)
                assert value.shape == (256, 512, 3), (row['case_id'], value.shape)
                result[index] = value
        return count, result
    finally:
        reader.close()


def preflight(plan):
    rows = csv_rows(ROOT / 'alignment/v16/evaluation/by_case.csv')
    rows = {r['case_id']: r for r in rows if r['model'] == 'native_official_memory'}
    assert set(rows) == {c['case_id'] for c in plan['cases']}
    selected, categories = [], set()
    for case in plan['cases']:
        if case['category'] not in categories:
            categories.add(case['category'])
            row = rows[case['case_id']]
            count, frames = video_frames(row, plan['fixed_steps'])
            selected.append(dict(case_id=case['case_id'], category=case['category'],
                                 frames=count, sampled_available=len(frames),
                                 video_sha256=sha(row['video'])))
    assert len(selected) == 4
    proof = dict(passed=True, checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 plan_sha256=plan['identity_sha256'],
                 existing_baseline_videos=selected, selection='first case per category, independent of outcomes',
                 new_GPU_jobs=0, new_rollouts=0, new_model_imports=0,
                 scope='Actual existing video frame count and dimensions; future extraction remains not run.')
    with (HERE / 'CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


def extract(plan):
    assert os.environ.get('SLURM_JOB_ID')
    assert read(HERE / 'CPU_preflight.json')['passed']
    summary = read(EVAL / 'summary.json')
    assert summary['status'] == 'completed40_new_plus40_reused_exposed_development'
    assert summary['new_valid_trials'] == summary['reused_valid_trials'] == 40
    assert summary['training_plan_sha256'] == plan['training_plan_sha256']
    assert summary['evaluation_source_sha256'] == plan['evaluation_source_sha256']
    rows = csv_rows(EVAL / 'by_case.csv')
    pairs = {r['case_id']: r for r in csv_rows(EVAL / 'paired_cases.csv')}
    values = {(r['setting'], r['case_id']): r for r in rows}
    assert len(rows) == len(values) == 80 and len(pairs) == 40
    for path, expected in summary['metadata_sha256'].items():
        assert sha(path) == expected, path
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    storage = read(ROOT / 'alignment/v6/storage.json')
    destination = Path(storage['assets_root']) / 'figures/v20_fixed_C0_target' / (
        'all_case_videos_CPU_' + os.environ['SLURM_JOB_ID'])
    destination.mkdir(parents=True, exist_ok=False)
    font_path = Path(matplotlib.__file__).parent / 'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 23)
    small = ImageFont.truetype(str(font_path), 18)
    frames, figures = [], []
    for case in plan['cases']:
        pair = pairs[case['case_id']]
        assert pair['initial_physics_exact'] == pair['initial_input_exact'] == 'True'
        sheet = Image.new('RGB', (2720, 770), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 8), f"{case['case_id']} | {case['category']} | task {case['task_index']} | {pair['comparison']}", font=font, fill='black')
        draw.text((15, 40), 'All40 cases, unfiltered. Paired starts and RNG rules; subsequent states diverge.', font=small, fill='black')
        draw.text((15, 67), 'Each frame: external | wrist. Last frame is pre-action, not a guaranteed terminal observation.', font=small, fill='black')
        for number, model in enumerate(plan['models']):
            row = values[model['setting'], case['case_id']]
            assert row['task_index'] == str(case['task_index']) and row['category'] == case['category']
            metadata = read(row['metadata'])
            assert metadata['success'] == (row['success'] == 'True')
            assert metadata['steps'] == int(row['steps'])
            count, selected = video_frames(row, plan['fixed_steps'])
            video_sha = sha(row['video'])
            top = 110 + number * 315
            draw.text((10, top + 15), model['label'], font=small, fill='black')
            draw.text((10, top + 50), 'SUCCESS' if metadata['success'] else 'FAILURE', font=small,
                      fill='#14612e' if metadata['success'] else '#a62929')
            draw.text((10, top + 80), str(count) + ' steps', font=small, fill='black')
            requested = plan['fixed_steps'] + [count - 1]
            for column, index in enumerate(requested):
                left = 155 + column * 512
                if index in selected:
                    sheet.paste(Image.fromarray(selected[index]), (left, top))
                    caption = ('last: ' if column == 4 else 'step ') + str(index)
                else:
                    draw.rectangle([left, top, left + 511, top + 255], fill='#eeeeee')
                    caption = f'step {index}: after termination'
                draw.text((left + 4, top + 264), caption, font=small, fill='black')
                frames.append(dict(case_id=case['case_id'], setting=model['setting'],
                    category=case['category'], comparison=pair['comparison'], video=row['video'],
                    video_sha256=video_sha, success=metadata['success'], steps=count,
                    requested_frame=index, available=index in selected, last_pre_action=column == 4))
        output = destination / (case['case_id'] + '.png')
        sheet.save(output)
        figures.append(dict(case_id=case['case_id'], category=case['category'], task_index=case['task_index'],
                            comparison=pair['comparison'], figure=str(output), sha256=sha(output)))
        print(json.dumps(figures[-1]), flush=True)
    assert len(frames) == 400 and len(figures) == 40
    write_csv(HERE / 'frames.csv', frames)
    write_csv(HERE / 'figures.csv', figures)
    result = dict(status='completed_CPU_all40_paired_video_extraction',
                  CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], actual_evaluation_summary_sha256=sha(EVAL / 'summary.json'),
                  actual_by_case_sha256=sha(EVAL / 'by_case.csv'), figures=figures, videos=80,
                  new_GPU_jobs=0, new_rollouts=0, human_reviews=0, AI_visual_review='pending actual inspection',
                  limitations='All40 cases included regardless of outcomes. Fixed sparse pre-action frames '
                              'can miss events; no causal same-state intervention or human review claimed.')
    with (HERE / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'figures'}, indent=2))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = load_plan()
    preflight(plan) if args.preflight else extract(plan)


if __name__ == '__main__':
    main()
