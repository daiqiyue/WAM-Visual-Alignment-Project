"""CPU-only sampling of existing simulator recordings and executed commands."""
import csv
import json
import os
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
from v33.common import now, sha, write
from ..common import BASE as EVALUATION, ASSETS, checked_plan
from ..budget import Budget, used_bytes

BASE = Path(__file__).resolve().parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    science, _ = checked_plan()
    protocol = json.loads((BASE/'protocol.json').read_text())
    assert protocol['frames_per_video'] == 8
    summary = json.loads((EVALUATION/'clean_results/summary.json').read_text())
    assert summary['status'] == 'completed_clean_fresh_head_development_CPU_verified'
    assert summary['valid_rollouts'] == 20
    rows = {r['case_id']: r for r in csv.DictReader((EVALUATION/'clean_results/rollouts.csv').open())}
    assert {r['case_id'] for r in rows.values() if r['success'] == '0'} == {'clean_t08_i08','clean_t09_i08'}
    admission = json.loads((EVALUATION/'capacity_admission.json').read_text())
    budget = Budget(EVALUATION, ASSETS, limit=admission['own_asset_limit_bytes'], per_case=16000000, max_active=1)
    destination = ASSETS/'clean_video_review'/('CPU_'+os.environ['SLURM_JOB_ID'])
    records = []
    with budget.locked() as ledger:
        assert used_bytes(ASSETS) + len(ledger['active'])*16000000 + protocol['asset_limit_bytes'] <= budget.limit
        assert not destination.exists()
        destination.mkdir(parents=True)
        for cid in protocol['case_ids']:
            row = rows[cid]
            path = Path(row['video'])
            assert row['checkpoint_sha256'] == summary['checkpoint_sha256']
            metadata = Path(row['metadata'])
            assert sha(metadata) == row['metadata_sha256']
            with av.open(str(path)) as video:
                count = sum(1 for _ in video.decode(video=0))
            assert count > 0
            wanted = np.linspace(0, count-1, 8).round().astype(int).tolist()
            frames = {}
            with av.open(str(path)) as video:
                for index, frame in enumerate(video.decode(video=0)):
                    if index in wanted:
                        frames[index] = frame.to_image().convert('RGB')
            assert set(frames) == set(wanted)
            sheet = Image.new('RGB', (1536, 920), 'white')
            draw = ImageDraw.Draw(sheet)
            draw.text((8,8), f"{cid} | simulator success={row['success']} | executed steps={row['steps']}", fill='black')
            draw.text((8,26), row['task'], fill='black')
            draw.text((8,44), 'Uniform sampled video frames; not asserted to equal policy step indices. AI frame review, not human review.', fill='black')
            for j, index in enumerate(wanted):
                x, y = (j%3)*512, 70+(j//3)*280
                image = frames[index]
                image.thumbnail((512,256))
                sheet.paste(image, (x,y+20))
                draw.text((x+4,y+3), f'video frame {index}/{count-1}', fill='black')
            image_path = destination/(cid+'.png')
            sheet.save(image_path)
            actions_path = path.parent/'actions.npy'
            actions = np.load(actions_path, allow_pickle=False)
            assert actions.shape == (int(row['steps']),7) and np.isfinite(actions).all()
            tail = actions[-min(50,len(actions)):]
            records.append(dict(case_id=cid, task=row['task'], success=bool(int(row['success'])),
                executed_steps=int(row['steps']), video_frames=count, sampled_frame_indices=wanted,
                video=dict(path=str(path),sha256=sha(path)), metadata=dict(path=str(metadata),sha256=sha(metadata)),
                image=dict(path=str(image_path),sha256=sha(image_path)),
                executed_actions=dict(path=str(actions_path),sha256=sha(actions_path),shape=list(actions.shape),
                    per_dimension_min=actions.min(0).tolist(),per_dimension_max=actions.max(0).tolist(),
                    last50_mean_translation_command_norm=float(np.linalg.norm(tail[:,:3],axis=1).mean()),
                    gripper_unique_commands=np.unique(actions[:,6]).tolist(),
                    interpretation='Executed command magnitudes, not measured object or robot displacement.')))
            print(cid, count, image_path, flush=True)
        assert used_bytes(destination) <= protocol['asset_limit_bytes']
        assert used_bytes(ASSETS) + len(ledger['active'])*16000000 <= budget.limit
    proof = dict(utc=now(),status='completed_existing_clean_video_sampling_CPU',CPU_job=os.environ['SLURM_JOB_ID'],
        sources={name:sha(BASE/name) for name in ['extract.py','protocol.json','CPU.sbatch']},
        clean_summary_sha256=sha(EVALUATION/'clean_results/summary.json'),science_sha256=science['identity_sha256'],
        records=records,actual_new_asset_bytes=used_bytes(destination),GPU_updates=0,new_rollouts=0,
        AI_visual_review='not_yet_done',human_review=False,old_artifacts_modified=False)
    write(BASE/'completed.json',proof)


if __name__ == '__main__':
    main()
