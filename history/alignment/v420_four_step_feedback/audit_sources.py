"""Bind the v184 paired summary's candidate_video field to its action archive."""

from pathlib import Path
import sys
from unittest.mock import patch

from . import evaluate


def main(jobs):
    reader = evaluate.read

    def read_with_candidate_metadata(path):
        data = reader(path)
        if Path(path) == evaluate.ANCHOR:
            for row in data['rows']:
                meta = Path(row['candidate_video']).with_name('metadata.json')
                recorded = reader(meta)
                assert recorded['case_id'] == row['case_id'] and recorded['success'] == bool(row['candidate'])
                assert recorded['checkpoint_sha256'] == data['checkpoints']['candidate']
                assert recorded['steps'] == row['candidate_steps']
                row['metadata'] = str(meta)
        return data

    with patch.object(evaluate, 'read', read_with_candidate_metadata):
        evaluate.audit(jobs)


if __name__ == '__main__':
    main(sys.argv[1:])
