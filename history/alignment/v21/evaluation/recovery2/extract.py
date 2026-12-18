"""Same all40 fixed video selection; use actual canonical-correction admission."""
from pathlib import Path
from v21.diagnostics.all_case_videos import extract as native
from .common import HERE, read


def main():
    proof = read(HERE / 'completed_report.json')
    assert proof['passed'] and proof['strict_matched_starts'] == 80
    original = native.read
    old = HERE.parent / 'recovery1/completed_report.json'
    def admitted_read(path):
        return proof if Path(path).resolve() == old.resolve() else original(path)
    try:
        native.read = admitted_read
        native.main()
    finally:
        native.read = original


if __name__ == '__main__': main()
