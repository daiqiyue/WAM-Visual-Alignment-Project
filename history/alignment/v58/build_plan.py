"""Bind the train-only geometric target feasibility audit before inspecting RGB."""
import json
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent


def main():
    assert not (BASE / 'plan.json').exists()
    split = json.loads((ROOT / 'dataset_split_v3.json').read_text())
    data = ROOT / 'phase1/assets' / split['repo_id']
    selected, paths = {}, [ROOT / 'dataset_split_v3.json', data / 'meta/info.json',
                           ROOT / 'alignment/v33/common.py', ROOT / 'alignment/v34/safe_storage.py']
    for task in range(10):
        episodes = [e for e in split['episodes'] if e['split'] == 'train' and e['task_index'] == task]
        chosen = sorted(episodes, key=lambda e: digest(['v58_train_projection', e['episode_index']]))[:2]
        selected[str(task)] = [e['episode_index'] for e in chosen]
        for episode in chosen:
            index = episode['episode_index']
            paths += [data / f'data/chunk-000/episode_{index:06d}.parquet',
                      data / f'videos/chunk-000/observation.images.image/episode_{index:06d}.mp4']
    package = ROOT / 'phase1/vendor/LIBERO/libero/libero'
    paths += list((package / 'bddl_files/libero_10').glob('*.bddl'))
    paths += list((package / 'envs/problems').glob('*.py'))
    paths += [package / 'envs/env_wrapper.py', ROOT / 'phase1/envs/models/lib/python3.10/site-packages/robosuite/utils/camera_utils.py']
    paths += list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch'))
    value = dict(created_utc=now(), selected_train_episodes=selected,
        selection='2 salted-hash episodes perclean train task; all25/50/75percent windows, no outcome/visibilityselection.',
        hypothesis='The existing8Dtrain state has EEFworldXYZ, although no full object state. A new training-only futureEEF attention target might be less dependent on background than diffuse Theiafeature-change maps. This audit does not admit training.',
        added_metadata='Officialclean LIBERO camera calibration from CPU ControlEnv without cameraobservations/renderers. Not originally present in LeRobotproprio; disclose if any future method uses it.',
        image_processing='Display all4coordinate flips; selectnone before actual source/image review. Projection is EEFsite, not objectmask/contact/futureRGB.',
        source_data_revision=split['revision'], episode_split_sha256=split['identity_sha256'],
        sources={str(p.relative_to(ROOT)): sha(p) for p in paths},
        shared_cap_bytes=400000000000, shared_new_reserve_bytes=10000000,
        conditional_fixed_pipeline_with_new_reserve_bytes=390192328983,
        new_GPU_compute=0, new_policy_updates=0, new_rollouts=0, no_Plus_data_or_state_use=True,
        policy_admission=False, failure_policy='Preservepartialoutputs; inspectactualCPUjobterminal/error; noGPUworkorblindretry.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    print(json.dumps(dict(identity_sha256=value['identity_sha256'], episodes=selected, source_count=len(value['sources']))))


if __name__ == '__main__':
    main()
