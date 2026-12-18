"""Small checkpoint, selection and wall-time contracts, including CPU tests."""
import re


def seconds(value):
    if value == 'UNLIMITED':
        return float('inf')
    days, body = value.split('-', 1) if '-' in value else ('0', value)
    assert re.fullmatch(r'\d+:\d\d:\d\d', body), value
    h, m, s = map(int, body.split(':'))
    return int(days) * 86400 + h * 3600 + m * 60 + s


def restore_coverage(data, coverage):
    assert coverage['split'] == data.split == 'train'
    data.coverage = set(coverage['windows'])
    data.episodes_used = set(coverage['episodes'])
    assert data.coverage_report() == coverage


def select_checkpoint(records, validation_records):
    """Same clean-only validation FM rule for all methods, not own teacher KL."""
    eligible = []
    for record in records:
        if record.get('role') != 'milestone':
            continue
        validation = next(v for v in validation_records if v['step'] == record['step'] and v['scope'] == 'full')
        eligible.append((validation['mean_action_loss'], record['step'], record))
    assert len(eligible) == 4
    return min(eligible, key=lambda row: (row[0], row[1]))[2]
