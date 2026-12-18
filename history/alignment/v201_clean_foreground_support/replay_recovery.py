"""Retain registered episodes when a different clean replay fails its end check."""

from copy import deepcopy
import json
import linecache
import os
from pathlib import Path
from unittest.mock import patch

from v164_clean_object_registration import probe

from . import masks


def endpoint_failure(error, replayer):
    end = error.__traceback__
    while end.tb_next is not None:
        end = end.tb_next
    source = end.tb_frame.f_code
    return (source is replayer.__code__ and linecache.getline(source.co_filename, end.tb_lineno).strip() ==
            'assert len(rows)==len(selected) and env.check_success() and done')


def run():
    plan = masks.checked()
    task = plan['tasks'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    previous = {entry['replay']['episode']: entry for entry in task['cases']}
    out = masks.BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_t{task['task']:02d}"
    replay = probe.replay

    def try_replay(environment, case, task):
        try:
            return replay(environment, case, task)
        except AssertionError as error:
            if not endpoint_failure(error, replay):
                raise
            known = previous[case['episode']]
            path = Path(known['registration'])
            assert masks.sha(path) == known['registration_sha256']
            blank = deepcopy(masks.read(path)['rows'])
            for row in blank:
                row['pose_ok'] = False
            # The frozen labeler will reject every view of this episode. Its
            # archived rows are needed only to retain exact rejection identities.
            record = dict(episode=case['episode'], split=case['split'], proof='original_replay_endpoint_assertion',
                          failed_checks_retained=True, accepted_masks=0, original_registration_sha256=masks.sha(path))
            with (out/'replay_endpoint_failures.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            print('REJECTED_REPLAY_ENDPOINT', case['episode'], flush=True)
            return dict(episode=case['episode'], split=case['split'], rows=blank)

    with patch.object(probe, 'replay', try_replay):
        masks.run()
    completed = masks.read(out/'completed.json')
    journal = out/'replay_endpoint_failures.jsonl'
    failures = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    seen = {item['episode'] for item in failures}
    assert not seen & {row['episode'] for row in completed['rows']}
    masks.write(out/'recovery_coverage.json', dict(job=completed['job'], task=completed['task'],
                attempted=completed['actual_episodes'], replay_endpoint_failures=failures,
                replay_valid=completed['actual_episodes']-len(failures),
                completed_sha256=masks.sha(out/'completed.json')))


if __name__ == '__main__':
    run()
