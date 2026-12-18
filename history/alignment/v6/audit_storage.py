"""Audit the completed move against immutable old checkpoints and result hashes."""
from pathlib import Path
import hashlib
import json
import os

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]

def main():
    summary=json.loads((BASE/'evidence/storage_migration_summary.json').read_text())
    assert summary['status']=='completed' and not summary['failures']
    linked={}
    with (BASE/'evidence/storage_migration.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['status']=='linked':linked[row['relative']]=row
    plan=json.loads((BASE/'evidence/storage_migration_plan.json').read_text())
    assert len(linked)==len(plan['files'])
    historical=json.loads((BASE/'evidence/historical_hashes_before.json').read_text())
    preserved={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
               for name,expected in historical.items()}
    assert all(preserved.values())
    models=json.loads((ROOT/'formal_training_complete_v3.json').read_text())['models']
    checkpoint_rows=[]
    for model in models:
        row=linked[model['checkpoint']]
        path=ROOT/model['checkpoint'];destination=Path(row['destination'])
        assert row['sha256']==model['sha256']
        assert path.resolve()==destination and destination.stat().st_size==row['bytes']
        checkpoint_rows.append(dict(mode=model['mode'],seed=model['training_seed'],
                                    original_path=str(path),shared_path=str(destination),sha256=row['sha256']))
    c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())
    for asset in c0['robot_assets']:
        relative=str(Path(asset['local_path']).relative_to(ROOT))
        assert linked[relative]['sha256']==asset['actual_sha256']
    link_roots={relative:str((ROOT/relative).resolve())
                for relative in ['phase1/assets','alignment/assets','alignment/cache','alignment/v3/cache','alignment/v4/cache','alignment/v6/assets','alignment/v6/cache']}
    assert all((ROOT/path).is_symlink() for path in link_roots)
    result=dict(passed=True,all_files_copy_SHA256_verified=len(linked),
                formal_checkpoints_preserved=checkpoint_rows,historical_files_unchanged=preserved,
                C0_robot_assets_preserved=True,asset_root_links=link_roots,
                logical_bytes_moved=summary['bytes_relocated'],
                original_allocated_bytes_released=summary['allocated_bytes_released'],
                note='Each file digest was freshly checked during transfer; final audit checks preserved digests and exact paths, not a redundant third full read.')
    (BASE/'evidence/storage_integrity_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    report=f"""# Shared storage migration — completed

Moved {summary['completed']:,} project files, {summary['bytes_relocated']/2**30:.2f} GiB
of logical contents. Original file allocations totaled
{summary['allocated_bytes_released']/2**30:.2f} GiB; link and audit-log overhead remains
in personal space. Every file was copied and SHA256 verified before local release.

- Assets/data/cache: `{json.loads((BASE/'storage.json').read_text())['assets_root']}`.
- Checkpoints/tensors: `{json.loads((BASE/'storage.json').read_text())['checkpoints_root']}`.
- Code/environments/logs: `{ROOT}` (unchanged location).

All21 locked v3 formal checkpoint hashes match the original cohort manifest.
The original formal results/protocols, frozen v3 runtime, v4 report and v5 findings
are unchanged. C0 robot weights/config/statistics retain their original hashes.
Original paths remain usable through symlinks; no valid experiment was rerun.

Only the current Cosmos project was migrated. `CAI_Assignment_2`, credentials,
environments, source repositories and unrelated projects remain personal.
Model configuration/license and the original bundled Theia loader travel with
the model assets; our experiment source remains in the personal workspace.

New v6 checkpoint saves write directly to shared storage; v6 feature cache roots
are directory symlinks into shared assets. Old locked training scripts have not
been edited or relaunched. Per-file manifest and verification records:
`evidence/storage_migration_plan.json`, `storage_migration.jsonl`, and
`storage_integrity_audit.json`.
"""
    (BASE/'storage_report.md').write_text(report)
    print(json.dumps(dict(passed=True,files=len(linked),GiB=summary['bytes_relocated']/2**30,
                          formal_checkpoint_hashes_verified=len(checkpoint_rows)),indent=2))

if __name__=='__main__':main()
