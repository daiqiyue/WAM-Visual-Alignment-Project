"""Represent episode-count keys as they appear in the training JSON receipt."""


def json_coverage(coverage):
    return dict(coverage, episodes={str(episode): count for episode, count in coverage['episodes'].items()})
