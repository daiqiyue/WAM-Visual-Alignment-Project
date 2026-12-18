"""Extract a fixed CPU-only review of already completed development videos."""
import json
import textwrap
from pathlib import Path
import av
from PIL import Image, ImageDraw, ImageFont
from .common import ASSETS, BASE, ROOT, digest, now, sha, write
from .safe_storage import storage_check


def main():
    directory = BASE / 'existing_video_review'
    plan = json.loads((directory / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    assert sha(ROOT / 'alignment/v33/results/rollouts.csv') == plan['source_csv_sha256']
    storage_check(30_000_000)
    assets = ASSETS / 'existing_video_review'
    assets.mkdir(exist_ok=False)
    (directory / 'sheets').symlink_to(assets, target_is_directory=True)
    font_path = ROOT / 'phase1/envs/models/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 16)
    small = ImageFont.truetype(str(font_path), 14)
    records = []
    labels = dict(baseline='No alignment', patch='Theia patch', cross_view='Cross-view')
    for case in plan['cases']:
        sheets = {camera: Image.new('RGB', (1752, 1010), 'white') for camera in plan['cameras']}
        metadata = {}
        canonical = None
        sources = {}
        for row, arm in enumerate(plan['models']):
            spec = case['models'][arm]
            path = Path(spec['metadata'])
            values = json.loads(path.read_text())
            assert values['status'] == 'completed' and values['v33_completed']
            assert values['case_id'] == case['case_id'] and values['checkpoint_sha256'] == spec['checkpoint_sha256']
            guard = json.loads(path.with_name('canonical_start_guard.json').read_text())
            assert guard['passed']
            if canonical is None:
                canonical = guard['actual']
            assert guard['actual'] == canonical
            with av.open(spec['video']) as container:
                frames = [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
            assert len(frames) == values['steps'] and all(frame.shape == (256, 512, 3) for frame in frames)
            indices = plan['fixed_pre_action_steps'] + [len(frames) - 1]
            metadata[arm] = dict(success=values['success'], steps=values['steps'], termination=values['termination_reason'])
            sources[arm] = dict(**spec, video_sha256=sha(spec['video']), metadata_sha256=sha(path), decoded_frames=len(frames))
            for camera_index, camera in enumerate(plan['cameras']):
                sheet = sheets[camera]
                draw = ImageDraw.Draw(sheet)
                draw.text((12, 8), f"Task {case['task_index']} · {case['case_id']} · {camera} camera", font=font, fill='black')
                title = textwrap.fill(values['base_task_name'].replace('_', ' '), width=155)
                draw.multiline_text((12, 32), title, font=small, fill='black')
                y = 105 + row * 290
                draw.text((8, y + 24), labels[arm], font=font, fill='black')
                draw.text((8, y + 50), 'Success' if values['success'] else 'Step limit', font=small, fill='black')
                draw.text((8, y + 73), f"{values['steps']} actions", font=small, fill='black')
                for column, index in enumerate(indices):
                    x = 166 + column * 263
                    title = f'Step {index}' if column < 5 else f'Last · step {index}'
                    draw.text((x, y), title, font=small, fill='black')
                    if index < len(frames):
                        image = Image.fromarray(frames[index][:, camera_index * 256:(camera_index + 1) * 256])
                        sheet.paste(image, (x, y + 23))
                    else:
                        draw.rectangle((x, y + 23, x + 255, y + 278), fill='#eeeeee')
                        draw.text((x + 20, y + 130), f"Ended after {values['steps']} actions", font=small, fill='black')
                draw.text((12, 990), 'Recorded simulator observations before each action. Sparse review. Trajectories diverge after the shared initial state.', font=small, fill='black')
            del frames
        paths = {}
        for camera, sheet in sheets.items():
            path = assets / f"task{case['task_index']:02d}_{camera}.png"
            sheet.save(path)
            paths[camera] = dict(path=str(path), sha256=sha(path))
        records.append(dict(task_index=case['task_index'], case_id=case['case_id'], sources=sources,
            outcomes=metadata, sheets=paths, initial_pairing_verified=True, agent_review='pending', human_review='not done'))
        print(case['case_id'], flush=True)
    write(directory / 'manifest.json', dict(status='sheets_completed_review_pending', utc=now(),
        plan_sha256=plan['identity_sha256'], source_script_sha256=sha(Path(__file__)), cases=records,
        new_rollouts=0, optimizer_updates=0, source='v33 exposed development videos', human_reviews=0))


if __name__ == '__main__':
    main()
