"""Review all four locked background cases of task 0 using saved evidence only."""
import csv
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from v33.common import now, sha, write
from v100_native_relation_evaluation.common import BASE as NATIVE

from .audit import read
from .common import BASE, checked_plan


def first_actions(ood, clean):
    before, after = (np.load(path / 'actions.npy', allow_pickle=False)[:8] for path in (clean, ood))
    assert before.shape == after.shape == (8, 7)
    assert np.isfinite(before).all() and np.isfinite(after).all()
    delta = after - before
    return dict(translation_RMS_per_axis=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                rotation_RMS_per_axis=float(np.sqrt(np.mean(delta[:, 3:6] ** 2))),
                gripper_commands_differing=int(np.count_nonzero(delta[:, 6])))


def sample(path):
    with av.open(str(path)) as video:
        total = sum(1 for _ in video.decode(video=0))
    assert total > 20
    desired = np.linspace(0, total-1, 6).round().astype(int).tolist()
    with av.open(str(path)) as video:
        frames = {index: frame.to_image().convert('RGB') for index, frame in enumerate(video.decode(video=0))
                  if index in desired}
    return [(index, frames[index]) for index in desired]


def by_case(path, arm):
    with path.open(newline='') as stream:
        return {row['case_id']: row for row in csv.DictReader(stream) if row['arm'] == arm}


def main():
    _, protocol = checked_plan()
    cases = [c for c in protocol['cases'] if c['task_index'] == 0 and c['category'] == 'Background Textures']
    assert len(cases) == 4
    comparison = BASE / 'matched_progress_latest.json'
    audited = {row['case_id']: row for row in read(comparison)['rows']}
    clean_fresh = by_case(BASE / 'clean_results/rollouts.csv', 'fresh_head')
    original = by_case(NATIVE / 'full_results/rollouts.csv', 'none')
    output = BASE / 'background_first_task_review'
    output.mkdir(exist_ok=True)
    records = []
    for case in cases:
        key = case['case_id']
        clean_key = f"clean_t00_i{case['spec']['init_state_id']:02d}"
        fresh, reference = audited[key], original[key]
        sheet = Image.new('RGB', (1536, 650), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((8,8), f'{key} | recorded simulator views sampled at six relative positions', fill='black')
        evidence = {}
        for i, (label, row, clean) in enumerate((('Fresh head / background', fresh, clean_fresh[clean_key]),
                ('Same fresh head / clean', clean_fresh[clean_key], clean_fresh[clean_key]),
                ('Native reference / background', reference, original[clean_key]))):
            dest, clean_dest = (Path(x['metadata']).parent for x in (row, clean))
            path = Path(row['video'])
            assert sha(row['metadata']) == row['metadata_sha256']
            state_file = 'first_current_before_guard.json'
            start, clean_start = (read(x / state_file)['actual'] for x in (dest, clean_dest))
            same = {field: start[field] == clean_start[field] for field in start}
            assert same['post_warmup_simulator_state_sha256'] and same['proprio_sha256'] and same['instruction']
            if i != 1:
                assert not same['image_sha256'] and not same['wrist_sha256']
            indexes = []
            draw.text((8, 34+i*205), f"{label}, success={row['success']}, steps={row['steps']}", fill='black')
            for j, (index, image) in enumerate(sample(path)):
                indexes.append(index)
                image.thumbnail((256,165))
                sheet.paste(image, (j*256,54+i*205))
                draw.text((j*256+5,222+i*205), f'video frame {index}', fill='black')
            evidence[label] = dict(video=str(path), video_sha256=sha(path), success=int(row['success']),
                                   sampled_video_frames=indexes, start_matches_own_clean=same,
                                   first_commands_vs_own_clean=first_actions(dest, clean_dest))
        image_path = output / (key + '.jpg')
        sheet.save(image_path, quality=86)
        records.append(dict(case=key, matched_clean=clean_key, image=str(image_path),
                            image_sha256=sha(image_path), evidence=evidence))
    write(output / 'evidence.json', dict(utc=now(), scope='all four task0 locked background cases',
          comparison_sha256=sha(comparison), records=records, new_rollouts=0, new_training_updates=0))


if __name__ == '__main__':
    main()
