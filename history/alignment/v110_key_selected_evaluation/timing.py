"""Missing timing is unavailable, never zero and never a reason to rerun outcome."""
import math


def checked_seconds(record,chunks):
    if record.get('available') is False:
        assert record['seconds'] is None and record['reason']=='valid_outcome_recovered_before_timing_commit'
        return None
    values=record['seconds']
    assert len(values)==chunks and all(math.isfinite(t) and t>0 for t in values)
    return values
