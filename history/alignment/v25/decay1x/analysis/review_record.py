"""Record explicit AI notes only after an actual displayed sparse-sheet review."""
import hashlib
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    entries=json.load(sys.stdin);root=HERE/'evidence'
    source=root/'videos_summary.json';manifest=json.loads(source.read_text())
    assert manifest['CPU_job']=='6946980' and len(manifest['figures'])==40
    figuremap={r['case_id']:r for r in manifest['figures']}
    previewdir=root/'video_review_previews_6946980'
    receipt=root/'actual_AI_reviews_6946980.json'
    if receipt.exists():value=json.loads(receipt.read_text())
    else:value=dict(scope='Actual AI review of fixed sparse six-step sheets, four policies each; not full video playback or human review',source_summary_sha256=sha(source),records=[],human_reviews=0,full_video_playbacks=0,goal_achieved=False)
    assert value['source_summary_sha256']==sha(source)
    existing={r['case_id'] for r in value['records']}
    for entry in entries:
        case=entry['case_id'];assert case in figuremap and case not in existing
        figure=figuremap[case];preview=previewdir/(case+'.png')
        assert sha(figure['figure'])==figure['sha256'] and preview.is_file()
        value['records'].append(dict(case_id=case,original_figure=figure['figure'],original_sha256=figure['sha256'],
             actual_viewed_preview=str(preview),preview_sha256=sha(preview),actual_AI_viewed=True,notes=entry['notes'],
             reviewed_UTC=datetime.now(timezone.utc).isoformat()))
        existing.add(case)
    value.update(actual_AI_case_sheets=len(existing),total_planned=40,state='completed_actual_AI_all40_sparse_sheets' if len(existing)==40 else 'partial_actual_AI_sparse_sheet_review')
    receipt.write_text(json.dumps(value,indent=2)+'\n');print('Actual reviewed sheets:',len(existing),'of40',flush=True)


if __name__=='__main__':main()
