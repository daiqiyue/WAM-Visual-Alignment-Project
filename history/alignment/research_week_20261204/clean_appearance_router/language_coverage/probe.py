"""Check whether a fixed clean-instruction resolver can index official Long paraphrases."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[2]
CLEAN = ALIGN / 'research_week_20261204/motion_direct/clean_motion_weights.json'
OFFICIAL = ALIGN / 'expanded_plus/protocol.json'
WITNESS = ALIGN / 'expanded_plus/readiness_proven.json'
LOCK = HERE / 'clean_resolver_lock.json'
RESULT = HERE / 'official_compatibility.json'

# The entity vocabulary comes from the ten canonical clean instructions.
# The aliases handle inflections and generic noun variants for those entities.
ENTITIES = {
    'yellow_white_mug': ('yellow and white mug', 'white and yellow mug', 'yellow white mug',
                         'yellow and white cup', 'white and yellow cup', 'yellow white cup'),
    'white_mug': ('white mug', 'white cup'),
    'plate': ('plate', 'plates', 'dish', 'dishes'),
    'pudding': ('chocolate pudding', 'pudding'),
    'microwave': ('microwave',),
    'stove': ('stove', 'stovetop', 'cooktop', 'stove top'),
    'moka': ('moka pot', 'moka pots'),
    'soup': ('alphabet soup',),
    'cream_cheese': ('cream cheese',),
    'tomato_sauce': ('tomato sauce',),
    'basket': ('basket',),
    'butter': ('butter',),
    'black_bowl': ('black bowl',),
    'drawer': ('drawer',),
    'book': ('book',),
    'caddy': ('caddy',),
}
ALIAS = {alias: entity for entity, aliases in ENTITIES.items() for alias in aliases}
NOUNS = re.compile(r'\b(?:' + '|'.join(sorted(map(re.escape, ALIAS), key=len, reverse=True)) + r')\b')
POWER_ON = re.compile(r'\b(?:turn|switch) (?:the )?(?:stove|stove top|stovetop|cooktop) on\b|'
                      r'\b(?:turn on|switch on|activate|ignite)\b')
REJECTION = re.compile(r'\b(?:do not|don t|never|not|rather than|instead of|turn off|switch off|remove from)\b')


def text(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + '\n')


def signature(instruction):
    words = ' '.join(re.findall(r'[a-z]+', instruction.casefold()))
    if REJECTION.search(words):
        return None
    entities = {ALIAS[hit.group()] for hit in NOUNS.finditer(words)}
    if POWER_ON.search(words):
        entities.add('power_on')
    return tuple(sorted(entities))


def canonical_prototypes(names):
    assert set(names.values()) == set(range(10))
    prototypes = {signature(instruction): task for instruction, task in names.items()}
    assert len(prototypes) == len(names) and None not in prototypes and min(map(len, prototypes)) >= 2
    return prototypes


def resolve(instruction, prototypes):
    return prototypes.get(signature(instruction))


def freeze():
    names = text(CLEAN)['instruction_map']
    prototypes = canonical_prototypes(names)
    for instruction, task in names.items():
        assert resolve(f'Please, {instruction.upper()}.', prototypes) == task
    assert resolve('Place alphabet soup and tomato sauce inside the basket, please.', prototypes) == 5
    assert resolve('Switch the stovetop on and set the moka-pot on it.', prototypes) == 3
    assert resolve('Place both moka pots onto the stove.', prototypes) == 6
    assert resolve('Do not put the moka pot on the stove.', prototypes) is None
    assert resolve('Put alphabet soup in the basket.', prototypes) is None
    assert resolve('Place the white mug, soup, and butter on the plate.', prototypes) is None
    output(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), source=digest(Path(__file__)),
                      clean_source=digest(CLEAN), prototypes={str(task): list(key) for key, task in prototypes.items()},
                      authored_checks=16, official_paraphrases_read=0, policy_rollouts=0,
                      acceptance='Every predeclared clean and language case must map to the expected task before a rollout panel.'))


def check_official():
    lock = text(LOCK)
    assert lock['source'] == digest(Path(__file__)) and lock['clean_source'] == digest(CLEAN)
    prototypes = {tuple(anchors): int(task) for task, anchors in lock['prototypes'].items()}
    assert prototypes == canonical_prototypes(text(CLEAN)['instruction_map'])
    protocol, readiness = text(OFFICIAL), text(WITNESS)
    assert readiness['protocol_sha256'] == protocol['identity_sha256'] and readiness['new_policy_rollouts'] == 0
    cases = [case for case in protocol['cases'] if case['category'] in ('Clean', 'Language Instructions')]
    assert Counter(case['category'] for case in cases) == {'Clean': 20, 'Language Instructions': 20}

    rows = []
    for case in cases:
        case_id = case['case_id']
        row = readiness['rows'][case_id]
        assert row['status'] == 'passed' and row['repeated_exact'] and row['raw_float64_sha256'] == case['raw_float64_sha256']
        query = row['first']['instruction']
        mapped = resolve(query, prototypes)
        expected = case['task_index']
        rows.append(dict(case=case_id, category=case['category'], expected=expected, matched=mapped,
                         anchors=signature(query), instruction=query,
                         classification='undecided' if mapped is None else 'correct' if mapped == expected else 'incorrect'))
    groups = {category: dict(Counter(row['classification'] for row in rows if row['category'] == category))
              for category in ('Clean', 'Language Instructions')}
    output(RESULT, dict(lock=digest(LOCK), official=digest(OFFICIAL), readiness=digest(WITNESS), groups=groups, rows=rows,
                        ready=all(row['classification'] == 'correct' for row in rows), optimizer_updates=0, policy_rollouts=0,
                        scope='Closed-set identification on a fixed set of equivalent instructions. '
                              'Simulator task IDs are used only after resolver prediction to score this audit.'))
    print(groups)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'official'))
    if parser.parse_args().command == 'freeze':
        freeze()
    else:
        check_official()
