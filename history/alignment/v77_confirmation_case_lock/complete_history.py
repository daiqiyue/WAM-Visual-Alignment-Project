"""Reuse the completed scan, stream its one large file, classify catalogs explicitly."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from prepare import BASE, ROOT, CASE_FIELDS, FIELDS, PLURAL, extract, sha


def main():
    source = BASE/'history_incomplete.json'
    audit = json.loads(source.read_text())
    assert len(audit['skipped']) == 1
    ignored = {
        ROOT/'alignment/evaluation_reservation_20261115/reservation_manifest.json',
        ROOT/'alignment/evaluation_reservation_20261115/reservation_manifest_reconciled.json'}
    exclusions = []
    occupied = set()
    for record in audit['relevant_records']:
        path = Path(record['path'])
        if path in ignored:
            assert sha(path) == record['sha256']
            catalog = json.loads(path.read_text())
            assert catalog['status'] == 'metadata_reservation_only_not_runnable_final'
            assert catalog['new_policy_rollouts'] == catalog['new_GPU_rendering'] == 0
            assert catalog['methods_and_model_hashes'] == 'notyetlocked; no launcherenabled'
            assert all(x['policy_execution'] == 'notrun_by_this_reservation' for x in catalog['plus_cases'])
            record['classification'] = 'available_state_catalog_only_not_execution_or_selected_protocol'
            exclusions.append(dict(path=str(path), sha256=record['sha256'],
                status=catalog['status'], new_policy_rollouts=0, new_GPU_rendering=0,
                reason='Enumerates all50available clean rows, not50executed or selected trials. '
                       'Existing real/planned cases remain excluded through other audited records.'))
        else:
            occupied.update(record['initialization_rows'])
    assert len(exclusions) == 2
    large = []
    for skipped in audit['skipped']:
        path = Path(skipped['path'])
        assert path.suffix == '.jsonl'
        checksum, found, lines, incomplete = hashlib.sha256(), set(), 0, False
        with path.open('rb') as stream:
            for line in stream:
                checksum.update(line)
                if not line.endswith(b'\n'):
                    incomplete = True
                    continue
                lines += 1
                if any(key.encode() in line for key in FIELDS | PLURAL | CASE_FIELDS):
                    extract(json.loads(line), found)
        assert not incomplete, 'Do not silently ignore unfinished historical metadata.'
        proof = dict(path=str(path), sha256=checksum.hexdigest(), bytes=path.stat().st_size,
                     fully_streamed_lines=lines, initialization_rows=sorted(found))
        large.append(proof)
        occupied.update(found)
        if found:
            audit['relevant_records'].append(dict(path=str(path), sha256=proof['sha256'],
                                                  initialization_rows=sorted(found), classification='streamed_large_metadata'))
    audit.update(occupied_rows=sorted(occupied), skipped=[],
        catalog_only_exclusions=exclusions, additional_large_file_audit=large,
        recovery_provenance=dict(utc=datetime.now(timezone.utc).isoformat(),
            initial_full_scan_sha256=sha(source), source_script_sha256=sha(__file__),
            preserved_initial_source_sha256=sha(BASE/'attempt0_failed/prepare.py'),
            preserved_initial_rule_sha256=sha(BASE/'attempt0_failed/selection_rule.json'),
            no_policy_outcomes_used=True, no_rescan_of64965files=True,
            correction='Separate metadata-only availability inventories from actual or specifically planned case records. '
                       'Preferred rows40/41/42, fallback ordering and duplicate tolerance unchanged.'))
    assert not (BASE/'history_resume.json').exists()
    (BASE/'history_resume.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(dict(occupied_execution_or_planned_rows=sorted(occupied),
                         large_metadata=large, catalog_only_exclusions=len(exclusions))))


if __name__ == '__main__':
    main()
