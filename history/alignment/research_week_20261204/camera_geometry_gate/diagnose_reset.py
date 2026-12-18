"""Compare individual reset signatures on a known case and new camera candidates."""

from expanded_plus.environment import bind_renderer, initialized, signature
from expanded_plus.protocol import checked
from v499_authorized_ice_evaluation.dispatch import live_allocation
from .qualify import HERE, read, sha, write
from .qualify_camera_panel import CANDIDATES, setup


def main():
    allocation = live_allocation()
    probe = HERE / f"reset_diagnostic_gpu_{allocation['JobId']}"
    probe.mkdir()
    cases = read(CANDIDATES)
    clean, camera = setup(cases['clean'][0]), setup(cases['camera'][0])
    control, = (case for case in checked()['cases'] if case['case_id'] == 'clean_t00_i09')
    _, env_type = bind_renderer(probe / 'renderer')
    observations = []
    for case in (control, clean, camera):
        both = []
        for _ in range(2):
            with initialized(env_type, case, 10) as (env, obs):
                both.append(signature(env, obs, case))
        first, second = both
        different = [name for name in first if first[name] != second[name]]
        observations.append(dict(case=case['case_id'], differing_fields=different, first=first, second=second))
        print(case['case_id'], different, flush=True)
    write(probe / 'completed.json', dict(job=allocation['JobId'], node=allocation['NodeList'],
                                        candidate_manifest=sha(CANDIDATES), observations=observations,
                                        policy_rollouts=0, optimizer_updates=0))


if __name__ == '__main__':
    main()
