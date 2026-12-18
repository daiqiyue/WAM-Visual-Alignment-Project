"""Persist only contact sheets actually viewed by the caller, in manifest order."""
import csv
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def append_review(notes):
    summary_path = HERE / 'summary.json'
    summary = json.loads(summary_path.read_text())
    progress_path = HERE / 'AI_frame_review_progress.json'
    progress = json.loads(progress_path.read_text())
    with (HERE / 'AI_frame_observations.csv').open(newline='') as stream:
        prior = list(csv.DictReader(stream))
    count = progress['images_actually_viewed']
    assert count == len(prior) == len(progress['viewed_case_ids'])
    assert [r['case_id'] for r in prior] == progress['viewed_case_ids']
    selected = summary['figures'][count:count + len(notes)]
    assert [r['case_id'] for r in selected] == [case for case, _ in notes]
    records = []
    for row, (case, note) in zip(selected, notes):
        path = Path(row['figure'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        records.append(dict(case_id=case, figure=str(path), figure_sha256=row['sha256'],
            category=row['category'], task_index=row['task_index'], comparison=row['comparison'],
            observation=note, scope='AI viewed fixed pre-action frames0/128/256/384+last; '
                'unavailable slots remain blank; no full video or human review'))
    batch_dir = HERE / 'review_batches'
    batch_dir.mkdir(exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (batch_dir / f'batch_{count+1:03d}_{count+len(records):03d}.json').open('x') as stream:
        stream.write(json.dumps(dict(checked_UTC=now, before=progress, actual_notes=records), indent=2) + '\n')
    with (HERE / 'AI_frame_observations.csv').open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prior[0]))
        writer.writerows(records)
    count += len(records)
    progress.update(status=('completed_actual_AI_frame_review_40of40' if count == 40 else
                           f'partial_actual_AI_frame_review_{count}of40'),
        checked_UTC=now, images_actually_viewed=count,
        viewed_case_ids=progress['viewed_case_ids'] + [r['case_id'] for r in records],
        next_cases=[r['case_id'] for r in summary['figures'][count:]], human_reviews=0,
        full_video_playbacks=0, next_method_selected=False)
    progress_path.write_text(json.dumps(progress, indent=2) + '\n')
    print(json.dumps(dict(images_actually_viewed=count, remaining=40-count,
                         newly_recorded=[r['case_id'] for r in records]), indent=2))
