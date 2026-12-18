"""CPU admission for missing native validation RGB, reusing old10 episodes."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
from .cache import HERE, ROOT, load_plan, read, original


def account(job):
    text = subprocess.check_output(['sacct', '-n', '-P', '-j', job,
        '--format=JobID,State,ElapsedRaw,ExitCode'], text=True)
    row = next(line.split('|') for line in text.splitlines() if line.split('|')[0] == job)
    assert row[1] == 'COMPLETED' and row[3] == '0:0', row
    return dict(job_id=job, state=row[1], allocated_GPU_seconds=int(row[2]))


def episode_row(plan, episode):
    import numpy as np
    path = Path(plan['asset_root']) / f"episode_{episode['episode_index']:06d}/metadata.json"
    data = read(path)
    assert data['status'] == 'completed_episode_image_cache'
    assert data['plan_sha256'] == plan['identity_sha256']
    assert data['split'] == 'validation' and data['episode_process_isolation']
    assert not data['physics_time_stepped']
    assert data['raw_arrays_sha256'] == episode['raw_arrays_sha256']
    assert data['raw_XML_sha256'] == episode['raw_XML_sha256']
    arrays = Path(data['RGB_array_path'])
    assert original.sha(arrays) == data['RGB_array_sha256']
    current = sorted(int(k) for k in episode['current_windows'])
    with np.load(arrays) as values:
        assert np.array_equal(values['frames'], episode['frames'])
        assert np.array_equal(values['current_frames'], current)
        clean, bg, proprio = values['clean_RGB'], values['background_current_RGB'], values['current_proprio']
        assert clean.shape == (len(episode['frames']), 2, 256, 256, 3) and clean.dtype == np.uint8
        assert bg.shape == (2, 2, 256, 256, 3) and bg.dtype == np.uint8
        assert proprio.shape == (2, 8) and np.isfinite(proprio).all()
        assert np.all(np.ptp(clean, axis=(2, 3, 4)) > 0), 'Constant native RGB view'
    assert len(data['quality']) == 2
    assert all(q['physics_and_proprio_exact'] and q['restore_RGB_exact']
               and q['raw_canonical_max_abs_drift'] <= 1e-12
               and sum(q['changed_pixels']) > 0 for q in data['quality'])
    health = read(ROOT / f"alignment/v20/retry1/jobs/gpu_health_{data['job_id']}.json")
    assert health['passed'] and health['actual_CUDA_matrix_product_sum'] == 32768.
    return dict(episode_index=episode['episode_index'], split='validation', current_windows=2,
                clean_states=len(episode['frames']), RGB_path=str(arrays), RGB_sha256=data['RGB_array_sha256'],
                bytes=arrays.stat().st_size, metadata_path=str(path), metadata_sha256=original.sha(path),
                origin_GPU_job=data['job_id'], source='new native validation-only cache')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    args = parser.parse_args()
    plan = load_plan()
    jobs = read(HERE / 'render_jobs.json')
    if args.phase == 'smoke':
        state = read(HERE / 'paired_data/smoke_render.json')
        assert state['status'] == 'completed_render_smoke' and len(state['completed_episodes']) == 1
        selected = [next(e for e in plan['episodes'] if e['episode_index'] == plan['smoke_episode'])]
        accounting = [account(jobs['GPU_smoke'])]
    else:
        assert read(HERE / 'smoke_render_admission.json')['passed']
        for shard in range(4):
            state = read(HERE / f'paired_data/render_shard{shard}.json')
            assert state['status'] == 'completed_render_shard'
            assert len(state['completed_episodes']) == state['planned_episodes']
        selected = plan['episodes']
        accounting = [account(jobs['GPU_smoke'])] + [account(jobs['GPU_shards'][str(i)]) for i in range(4)]
    rows = [episode_row(plan, e) for e in selected]
    if args.phase == 'full':
        old = read(ROOT / 'alignment/v14/paired_data/render_audit.json')
        all_ids = {e['episode_index'] for e in read(HERE / 'windows.json')['windows']}
        reused = [dict(r, source='unchanged old10 native validation episodes') for r in old['rows']
                  if r['episode_index'] in all_ids]
        assert len(reused) == 10
        for row in reused:
            assert row['split'] == 'validation' and original.sha(row['RGB_path']) == row['RGB_sha256']
        rows += reused
        assert len(rows) == len({r['episode_index'] for r in rows}) == 71
        assert {r['episode_index'] for r in rows} == all_ids
    result = dict(passed=True, phase=args.phase, status='completed_native_validation_cache_admission',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], cached_episodes=len(rows), rows=rows,
        new_native_episodes=len(selected), reused_old_native_episodes=10 if args.phase == 'full' else 0,
        window_count=sum(r['current_windows'] for r in rows), physics_time_stepped=False,
        physics_proprio_and_RGB_restore_exact=True, nonconstant_native_RGB_checked=True,
        allocated_new_GPU_jobs=accounting, allocated_new_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in accounting),
        cost_scope='Separate validation71-data cohort; add once to model cohort for whole-round cost, do not overwrite frozen evaluation report.',
        new_training_updates=0, new_policy_rollouts=0, expanded_model_validation='not_run', goal_achieved=False)
    if args.phase == 'smoke':
        import numpy as np
        from PIL import Image, ImageDraw
        storage = read(ROOT / 'alignment/v6/storage.json')
        destination = Path(storage['assets_root']) / ('figures/v20_fixed_C0_target/validation71_smoke_CPU_' + os.environ['SLURM_JOB_ID'])
        destination.mkdir(parents=True, exist_ok=False)
        image = Image.new('RGB', (2560, 570), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((8, 8), 'Native demonstration RGB, validation data. External | wrist. Offsets0/2/4/6/8. Two fixed windows.', fill='black')
        with np.load(rows[0]['RGB_path']) as values:
            frames = values['frames']; clean = values['clean_RGB']
            for row, current in enumerate(sorted(int(k) for k in selected[0]['current_windows'])):
                for column, offset in enumerate([0, 2, 4, 6, 8]):
                    converted = min(current + offset, selected[0]['episode_length'] - 1)
                    position = int(np.flatnonzero(frames == converted)[0])
                    image.paste(Image.fromarray(np.concatenate(clean[position], axis=1)), (column * 512, 35 + row * 267))
        target = destination / 'native_RGB.png'; image.save(target)
        result.update(preview=str(target), preview_sha256=original.sha(target), AI_image_review='pending actual inspection', human_reviews=0)
    with (HERE / f'{args.phase}_render_admission.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
