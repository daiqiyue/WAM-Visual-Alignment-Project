"""Install only missing official assets from the audited pinned scene closure."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
import zipfile
import zlib

from prepare_plus_assets import RangeReader
from v33.common import SHARED, now, sha, write
from v34 import safe_storage
from v107_action_key_main import common as main_train
from v110_key_selected_evaluation import common as selected_eval
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation import common as fresh_eval
from v112_fresh_head_evaluation.budget import used_bytes
from v112_fresh_head_evaluation.early_ood_admission import remaining_before_main_verification
from v113_grouped_patch_alignment.train_pair import ASSETS as PATCH_ASSETS, BASE as PATCH, RESERVATION

from .heldout_scene_assets import OFFICIAL, OUT, OUTPUT, VENDOR, archive_info, indexed

DESTINATION = SHARED / 'assets/cosmos_visual_alignment/evaluation_exposure/locked_long_scene_assets'
NEW_ASSET_RESERVE = 20_000_000


def read(path):
    return json.loads(path.read_text())


def reservations():
    selected_limit = read(selected_eval.BASE / 'execution_plan.json')['new_evaluation_plus_logs_reservation_bytes']
    selected_used = used_bytes(selected_eval.ASSETS)
    if (main_train.BASE / 'completed.json').is_file():
        native = 0 if (selected_eval.BASE/'full_completed.json').is_file() else max(0, selected_limit-selected_used)
    else:
        main_limit = read(main_train.BASE / 'plan.json')['all_new_reservation_bytes']
        native = remaining_before_main_verification(main_limit, used_bytes(main_train.ASSETS), selected_limit, selected_used)
    fresh_limit = read(fresh_eval.BASE / 'execution_plan.json')['full_reservation_bytes']
    fresh = 0 if (fresh_eval.BASE/'full_completed.json').is_file() else max(0, fresh_limit-used_bytes(fresh_eval.ASSETS))
    patch_train = 0 if (PATCH/'training_completed.json').is_file() else max(0, RESERVATION-used_bytes(PATCH_ASSETS))
    patch_eval = 0 if (PATCH/'closed_loop/full_results/summary.json').is_file() else max(
        0, 972_984_934-used_bytes(PATCH_ASSETS/'closed_loop'))
    return dict(native=native, fresh=fresh, patch_train=patch_train, patch_eval=patch_eval, new_assets=NEW_ASSET_RESERVE,
                existing_eval_margin=100_000_000)


def exact(path, row):
    data = path.read_bytes()
    assert len(data) == row['archive_bytes'] and zlib.crc32(data) & 0xffffffff == row['CRC32'], path
    return hashlib.sha256(data).hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    job = os.environ['SLURM_JOB_ID']
    proof_path = OUT / 'heldout_scene_closure_CPU_7186298.json'
    proof = read(proof_path)
    assert proof['status'] == 'finished_official_scene_closure_audit' and not proof['conflicting_existing']
    assert proof['candidate_sha256'] == sha(OUTPUT) and proof['official_inventory_sha256'] == sha(OFFICIAL)
    missing = {name: row for name, row in proof['files'].items() if row['state'] == 'missing'}
    assert 0 < sum(row['archive_bytes'] for row in missing.values()) == proof['missing_asset_bytes'] < NEW_ASSET_RESERVE
    inventory, item, url = archive_info()
    assert proof['revision'] == inventory['revision'] and proof['archive_reference_sha256'] == item['lfs']['sha256']
    result_path = OUT / f'heldout_assets_install_CPU_{job}.json'
    result = dict(utc=now(), status='staging_verified_official_entries', CPU_job=job, planned_files=len(missing),
                  planned_payload_bytes=proof['missing_asset_bytes'], closure_audit_sha256=sha(proof_path), files=[])
    write(result_path, result)
    reader = RangeReader(url, item['size'])
    try:
        with TemporaryDirectory() as folder:
            stages = {}
            with zipfile.ZipFile(reader) as archive:
                lookup = indexed(archive)
                for i, (name, row) in enumerate(missing.items()):
                    path = PurePosixPath(name)
                    assert not path.is_absolute() and '..' not in path.parts
                    info = lookup[name]
                    assert info.file_size == row['archive_bytes'] and info.CRC == row['CRC32']
                    stage = Path(folder) / str(i)
                    stage.write_bytes(archive.read(info))
                    stages[name] = (stage, exact(stage, row))
            safe_storage.BASE = OUT
            with storage_snapshot_lock():
                result['reservations'] = reservations()
                result['storage_before'] = safe_storage.storage_check(sum(result['reservations'].values()))
                write(result_path, result)
                for name, row in missing.items():
                    stage, digest_value = stages[name]
                    local = VENDOR / 'assets' / name
                    physical = DESTINATION / name
                    if local.is_file():
                        assert exact(local, row) == digest_value
                        state = 'reused_already_present'
                    else:
                        assert not os.path.lexists(local), f'Preserve existing alias: {local}'
                        if physical.exists():
                            assert exact(physical, row) == digest_value
                        else:
                            physical.parent.mkdir(parents=True, exist_ok=True)
                            tmp = physical.with_name(physical.name + '.partial.' + job)
                            assert not tmp.exists()
                            shutil.copyfile(stage, tmp)
                            assert exact(tmp, row) == digest_value
                            tmp.replace(physical)
                        local.parent.mkdir(parents=True, exist_ok=True)
                        local.symlink_to(physical)
                        assert exact(local, row) == digest_value
                        state = 'installed_exact_crc_and_sha256'
                    result['files'].append(dict(name=name, bytes=row['archive_bytes'], sha256=digest_value,
                                                state=state, physical=str(local.resolve())))
                    write(result_path, result)
        for name, row in proof['files'].items():
            exact(VENDOR / 'assets' / name, row)
        result.update(status='all_locked_scene_closure_entries_verified', full_closure_files=len(proof['files']),
                      existing_assets_replaced=0, new_policy_rollouts=0)
    except Exception as error:
        result.update(status='asset_install_failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['http_bytes_received'] = reader.downloaded
        write(result_path, result)


if __name__ == '__main__':
    main()
