"""Read saved clean action changes before and after a verified contact event."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from v33.common import sha, write
from v213_bilateral_contact_readout import probe as contact
from v227_clean_metric_geometry.depth import read

from . import qualify


def run():
    source = qualify.BASE / "verified.json"
    qualification = read(source)
    actions = Path(qualification["source"])
    assert sha(actions) == qualification["source_sha256"]
    assert qualification["policy_updates"] == qualification["new_scored_rollouts"] == 0
    original = contact.checked()
    first = {}
    for record in original["records"]["validation"]:
        assert record["split"] == "validation" and record["pose_all_verified"] and record["transport_metres"] >= .02
        episode = record["episode"]
        first[episode] = min(record["event"], first.get(episode,record["event"]))
    groups = defaultdict(lambda: defaultdict(list))
    provenance = []
    for row in read(actions)["rows"]:
        ep, time = row["episode"],int(row["key"].rsplit(":frame",1)[1])
        event = first.get(ep)
        if event is None:
            stage = "unregistered"
        else:
            stage = ("pre_event" if time + 7 < event else "at_or_after_event" if time >= event else "spans_event")
        groups[stage][ep].append(row["scores"])
        provenance.append(dict(key=row["key"],stage=stage,earliest_registered_contact=event))
    totals = {}
    for stage, episodes in groups.items():
        totals[stage] = dict(episodes=len(episodes), windows=sum(map(len,episodes.values())), metrics={})
        for key in ("mae","first_four"):
            values = {method:mean(mean(s[method][key] for s in obs) for obs in episodes.values()) for method in qualify.ARMS}
            totals[stage]["metrics"][key] = values
    artifact = dict(read_only=True, formulation="earliest registered event, possibly later than first physical contact",
                    scopes=totals, rows=provenance,
                    sources={str(x):sha(x) for x in (source,actions,contact.PLAN)})
    dest = qualify.BASE/"stage_readback.json"
    if not dest.exists():
        write(dest,artifact)
    print(totals,flush=True)


if __name__ == "__main__":
    run()
