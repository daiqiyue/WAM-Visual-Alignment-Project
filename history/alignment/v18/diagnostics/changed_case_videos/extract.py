"""Review every changed case in the two matched Theia contrasts, using old videos."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = json.loads((HERE / 'plan.json').read_text())
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert not (HERE / 'summary.json').exists()
    destination = Path(plan['figures_directory'])
    destination.mkdir(parents=True, exist_ok=False)
    font_path = Path(matplotlib.__file__).parent / 'mpl-data/fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 23)
    small = ImageFont.truetype(str(font_path), 18)
    frames, figures = [], []
    for case in plan['cases']:
        sheet = Image.new('RGB', (2720, 1400), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 8), case['case_id'] + ' | ' + case['category'] + ' | task ' + str(case['task_index']), font=font, fill='black')
        draw.text((15, 40), 'All outcome changes in matched Theia contrasts. Existing seed0 videos. Start paired; later states diverge.', font=small, fill='black')
        draw.text((15, 67), 'Each image: external | wrist. Last image is pre-action, not a guaranteed terminal observation.', font=small, fill='black')
        for row, model in enumerate(case['models']):
            video = Path(model['video'])
            assert sha(video) == model['video_sha256']
            reader = imageio.get_reader(str(video))
            try:
                count = reader.count_frames()
                assert count == model['steps']
                top = 110 + row * 315
                draw.text((10, top + 15), model['label'], font=small, fill='black')
                draw.text((10, top + 50), 'SUCCESS' if model['success'] else 'FAILURE', font=small, fill='#14612e' if model['success'] else '#a62929')
                draw.text((10, top + 80), str(count) + ' steps', font=small, fill='black')
                requested = plan['fixed_steps'] + [count - 1]
                for column, index in enumerate(requested):
                    left = 155 + column * 512
                    if index < count:
                        frame = reader.get_data(index)
                        assert frame.shape == (256, 512, 3)
                        sheet.paste(Image.fromarray(frame), (left, top))
                        caption = ('last: ' if column == len(requested) - 1 else 'step ') + str(index)
                    else:
                        draw.rectangle([left, top, left + 511, top + 255], fill='#eeeeee')
                        caption = f'step {index}: after termination'
                    draw.text((left + 4, top + 264), caption, font=small, fill='black')
                    frames.append(dict(case_id=case['case_id'], model=model['model'], video=str(video), video_sha256=model['video_sha256'], success=model['success'], steps=count, requested_frame=index, available=index < count, last_pre_action=column == len(requested) - 1))
            finally:
                reader.close()
        output = destination / (case['case_id'] + '.png')
        sheet.save(output)
        figures.append(dict(case_id=case['case_id'], figure=str(output), sha256=sha(output)))
        print(json.dumps(figures[-1]), flush=True)
    with (HERE / 'frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    result = dict(status='completed_CPU_existing_video_extraction', CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_plan_sha256=sha(HERE / 'plan.json'), figures=figures, videos=24, new_GPU_jobs=0, new_rollouts=0, human_reviews=0, AI_visual_review='pending actual inspection', limitations='Outcome-selected diagnostics, all positive and negative changes in two matched contrasts; not a new performance denominator or a causal same-state intervention.')
    (HERE / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
