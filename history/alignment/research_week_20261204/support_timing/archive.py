"""Preserve exact support experiments and learned readouts under the existing cap."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha

HERE = Path(__file__).resolve().parent


def main(out, counterfactual, export, fit):
    files = {}
    for artifact in (counterfactual, export, fit):
        manifest = artifact/'verified.json'
        data = read(manifest)
        assert data['plus_training_inputs'] == 0
        files[str(manifest)] = sha(manifest)
        for path, digest in data.get('assets', {}).items():
            assert sha(Path(path)) == digest
            files[path] = digest
    assert len(files) == 10
    publish(HERE, files, 'support_timing_dec05', out.name+'_shared_receipt.json')


if __name__ == '__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
