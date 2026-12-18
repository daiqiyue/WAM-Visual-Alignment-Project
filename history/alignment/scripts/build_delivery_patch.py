"""Export reviewable source changes without models, environments or credentials."""
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    pairs = [
        ('phase1/wrappers/models.py', 'phase1/evidence/code_snapshots/6598256/dit4dit/models.py'),
        ('phase1/scripts/run_diagnostic.py', 'phase1/evidence/code_snapshots/6598256/dit4dit/run_diagnostic.py'),
    ]
    new = []
    for folder in ['alignment/src', 'alignment/scripts', 'alignment/configs']:
        new.extend(p for p in (ROOT / folder).rglob('*')
                   if p.is_file() and p.suffix in ['.py', '.sbatch', '.json', '.yaml'])
    new += [ROOT / 'alignment' / name for name in [
        'README.md', 'data_manifest.json', 'evaluation_manifest.json',
        'formal_protocol.json', 'recording_policy.json', 'checkpoint_selection.json',
        'teacher_cache_manifest.json']]
    pairs += [(str(p.relative_to(ROOT)), None) for p in sorted(new)]
    patch, files = [], []
    for file, baseline in pairs:
        path = ROOT / file
        before = (ROOT / baseline).read_text().splitlines(keepends=True) if baseline else []
        after = path.read_text().splitlines(keepends=True)
        patch.extend(difflib.unified_diff(before, after,
                     fromfile='a/' + file if baseline else '/dev/null', tofile='b/' + file))
        files.append({'file': file, 'baseline_snapshot': baseline,
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    dest = ROOT / 'alignment/evidence'
    (dest / 'implementation.patch').write_text(''.join(patch))
    (dest / 'implementation_sources.json').write_text(json.dumps({
        'root_is_git_repository': False, 'original_vendor_repositories_retained': True,
        'diff_baseline': 'successful native recovery snapshot6598256; new alignment sources separately named',
        'excludes': ['weights', 'datasets', 'environments', 'credentials', 'vendor trees', 'generated media'],
        'files': files}, indent=2) + '\n')
    print(f'Exported {len(files)} source/config files and {len(patch)} diff lines')


if __name__ == '__main__':
    main()
