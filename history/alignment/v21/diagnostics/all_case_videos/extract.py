"""CPU fixed-frame sheets from all160 existing trials, no policy execution."""
import csv
import datetime
import json
import os
from pathlib import Path
from v21.common import ROOT, read, sha, checked
from v21.training_common import completed
from v20.retry1.diagnostics.all_case_videos.extract import video_frames, write_csv

HERE = Path(__file__).resolve().parent
EVAL = ROOT / 'alignment/v21/evaluation'


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = checked(HERE / 'plan.json')
    summary = read(EVAL / 'summary.json')
    completed(summary['CPU_job'])
    assert summary['new_valid_trials'] == summary['reused_valid_trials'] == 80
    assert summary['training_plan_sha256'] == plan['training_plan_sha256']
    assert summary['evaluation_source_sha256'] == plan['evaluation_source_sha256']
    recovery = read(EVAL / 'recovery1/completed_report.json')
    assert recovery['passed'] and recovery['summary_sha256'] == sha(EVAL / 'summary.json')
    records = rows(EVAL / 'by_case.csv')
    values = {(r['setting'], r['case_id']): r for r in records}
    assert len(values) == len(records) == 160
    pairs = rows(EVAL / 'paired_cases.csv')
    matched = {p['case_id']: p for p in pairs if p['control'] == 'new_aug' and p['method'] == 'new_memory'}
    assert len(matched) == 40
    for path, expected in summary['metadata_sha256'].items():
        assert sha(path) == expected
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    storage = read(ROOT / 'alignment/v6/storage.json')
    destination = Path(storage['assets_root']) / 'figures/v21_optical_background' / ('all_case_videos_CPU_' + os.environ['SLURM_JOB_ID'])
    destination.mkdir(parents=True, exist_ok=False)
    fontpath = Path(matplotlib.__file__).parent / 'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(fontpath), 23)
    small = ImageFont.truetype(str(fontpath), 18)
    frames, figures = [], []
    for case in plan['cases']:
        pair = matched[case['case_id']]
        assert pair['initial_physics_exact'] == pair['initial_input_exact'] == 'True'
        sheet = Image.new('RGB', (2720, 1390), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 8), f"{case['case_id']} | {case['category']} | task {case['task_index']} | new Memory vs new aug: {pair['comparison']}", font=font, fill='black')
        draw.text((15, 40), 'All40 cases, no selection. Same starts/RNG rules; subsequent states diverge. External | wrist.', font=small, fill='black')
        draw.text((15, 67), 'Fixed0/128/256/384/last pre-action frames. Post-termination cells blank. Last is not guaranteed terminal.', font=small, fill='black')
        for number, model in enumerate(plan['models']):
            row = values[model['setting'], case['case_id']]
            assert row['task_index'] == str(case['task_index']) and row['category'] == case['category']
            metadata = read(row['metadata'])
            assert metadata['success'] == (row['success'] == 'True') and metadata['steps'] == int(row['steps'])
            count, selected = video_frames(row, plan['fixed_steps'])
            video_sha = sha(row['video'])
            top = 110 + number * 315
            draw.text((10, top + 15), model['label'], font=small, fill='black')
            draw.text((10, top + 50), 'SUCCESS' if metadata['success'] else 'FAILURE', font=small,
                      fill='#14612e' if metadata['success'] else '#a62929')
            draw.text((10, top + 80), str(count) + ' steps', font=small, fill='black')
            for column, index in enumerate(plan['fixed_steps'] + [count - 1]):
                left = 155 + column * 512
                if index in selected:
                    sheet.paste(Image.fromarray(selected[index]), (left, top))
                    caption = ('last: ' if column == 4 else 'step ') + str(index)
                else:
                    draw.rectangle([left, top, left + 511, top + 255], fill='#eeeeee')
                    caption = f'step {index}: after termination'
                draw.text((left + 4, top + 264), caption, font=small, fill='black')
                frames.append(dict(case_id=case['case_id'], setting=model['setting'], category=case['category'],
                    matched_comparison=pair['comparison'], video=row['video'], video_sha256=video_sha,
                    success=metadata['success'], steps=count, requested_frame=index,
                    available=index in selected, last_pre_action=column == 4))
        output = destination / (case['case_id'] + '.png')
        sheet.save(output)
        figures.append(dict(case_id=case['case_id'], category=case['category'], task_index=case['task_index'],
                            matched_comparison=pair['comparison'], figure=str(output), sha256=sha(output)))
        print(json.dumps(figures[-1]), flush=True)
    assert len(frames) == 800 and len(figures) == 40
    write_csv(HERE / 'frames.csv', frames)
    write_csv(HERE / 'figures.csv', figures)
    result = dict(status='completed_CPU_all40_four_setting_video_extraction', CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=plan['identity_sha256'],
        actual_evaluation_summary_sha256=sha(EVAL / 'summary.json'), actual_by_case_sha256=sha(EVAL / 'by_case.csv'),
        figures=figures, videos=160, new_GPU_jobs=0, new_rollouts=0, human_reviews=0,
        AI_visual_review='pending actual inspection',
        limits='All cases retained regardless of outcomes. Sparse pre-action frames may miss events; no human review, full playback or same-state causal intervention claimed.')
    with (HERE / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'figures'}, indent=2))


if __name__ == '__main__':
    main()
