"""Build and validate the synthetic HLO resource-retrieval benchmark."""

import random
import re
from dataclasses import asdict
from pathlib import Path

from rdflib import Graph, Literal, OWL, RDF, RDFS, XSD

from . import validate_partitions, validate_questions
from ..io import config, new_run, read_jsonl, resolve, write_json, write_jsonl
from ..knowledge import EXT, HLO, LEVELS, template_query
from ..pipeline import Runtime
from ..recommendation import Resource, eligibility

DATA = Path('data/resource_training')
TEST_SPLITS = ('test_unseen_skill', 'test_seen_skill')
SPLITS = ('train', 'validation', *TEST_SPLITS)
TARGET = 'SKILL {code} LEVEL {level} MAX {minutes}'
SLOTS = re.compile(r'SKILL\s+(K[0-9]{3})\s+LEVEL\s+(' + '|'.join(LEVELS) + r')\s+MAX\s+([0-9]{1,3})')
BUDGETS = (10, 15, 20, 30, 45, 60)
MASTERY = (0.12, 0.35, 0.55, 0.75, 0.9)
VARIANTS = (
    ('Primer', 6, 0.20, 0.78, LEVELS, False),
    ('Worked Case', 12, 0.55, 0.88, LEVELS, False),
    ('Advanced Case', 18, 0.85, 0.98, ('Senior', 'Fellow'), True),
    ('Extended Case', 12, 0.80, 0.96, ('Junior',), False),
    ('Short Review', 8, 0.35, 0.84, LEVELS, False),
    ('Reference Chapter', 45, 0.50, 0.99, LEVELS, False),
)
PHRASINGS = (
    'Find resources for {s} for a {l} learner within {m} minutes.',
    'I have {m} minutes at {l} level to study {s}.',
    'Which {s} learning resources suit {l} level and {m} minutes?',
    'Recommend {s} material for a {l} resident with {m} minutes available.',
    'As a {l} trainee with only {m} minutes, what should I read on {s}?',
    'Show me {m}-minute learning resources about {s} for {l} level.',
)


def parse_slots(text):
    match = SLOTS.fullmatch(text.strip()) if isinstance(text, str) else None
    if match and int(match[3]) > 0:
        return {'code': match[1], 'level': match[2], 'minutes': int(match[3])}
    return None


def load_runtime(data, runtime_config):
    cfg = config(runtime_config)
    for field, filename in [('catalog', 'catalog.ttl'), ('resources', 'resources.json'), ('aliases', 'aliases.json')]:
        cfg[field] = str((Path(data) / filename).resolve())
    return Runtime(cfg)


def load_splits(data):
    splits = {name: read_jsonl(Path(data) / f'questions.{name}.jsonl') for name in SPLITS}
    validate_partitions({name: splits[name] for name in SPLITS[:-1]})
    seen = splits['test_seen_skill']
    validate_questions(seen)
    train = splits['train']
    if {row['family_id'] for row in seen} != {row['family_id'] for row in train}:
        raise ValueError('The seen-skill test must cover the training skills')
    if {row['phrasing'] for row in seen} & {row['phrasing'] for row in train}:
        raise ValueError('Seen-skill test phrasings must be held out from training')
    other_rows = train + splits['validation'] + splits['test_unseen_skill']
    if {row['id'] for row in seen} & {row['id'] for row in other_rows}:
        raise ValueError('Resource split question IDs must be disjoint')
    if {' '.join(row['question'].casefold().split()) for row in seen} & {
        ' '.join(row['question'].casefold().split()) for row in other_rows
    }:
        raise ValueError('Resource split question texts must be disjoint')
    for rows in splits.values():
        for row in rows:
            slots = {'code': row['family_id'], **{key: row['context'][key] for key in ('level', 'minutes')}}
            if (row['data_status'] != 'synthetic' or parse_slots(row['target']) != slots
                    or row['skill'] != str(HLO[slots['code']])):
                raise ValueError(f"Invalid synthetic resource target for {row['id']}")
    return splits


def build_resource_data(runtime_config, output, seed=42):
    cfg = config(runtime_config)
    ontology = Graph().parse(resolve(cfg, cfg['ontology']), format='xml')
    labels = {
        str(term).removeprefix(str(HLO)): str(ontology.value(term, RDFS.label))
        for term in sorted(ontology.subjects(RDFS.subClassOf, HLO.ClinicalSkill))
    }
    if len(labels) < 9 or any(not parse_slots(TARGET.format(code=code, level='Junior', minutes=10)) for code in labels):
        raise ValueError('Expected at least nine HLO clinical skills with Kxxx identifiers')
    rng = random.Random(seed)
    catalog = Graph(bind_namespaces='none')
    catalog.bind('hlo', HLO)
    catalog.bind('ext', EXT)
    catalog.add((EXT.estimatedDurationMinutes, RDF.type, OWL.DatatypeProperty))
    catalog.add((EXT.estimatedDurationMinutes, RDFS.domain, HLO.LearningResource))
    catalog.add((EXT.estimatedDurationMinutes, RDFS.range, XSD.integer))
    for level in LEVELS:
        catalog.add((EXT[f'level/{level}'], RDF.type, HLO[level]))
        catalog.add((EXT[f'level/{level}'], RDF.type, HLO.ResidentLevel))

    resources = {}
    for code, label in labels.items():
        skill, objective, competency = (EXT[f'{kind}/{code}'] for kind in ('skill', 'objective', 'competency'))
        catalog.add((skill, RDF.type, HLO[code]))
        catalog.add((skill, RDF.type, HLO.ClinicalSkill))
        catalog.add((objective, RDF.type, HLO.LearningObjective))
        catalog.add((competency, RDF.type, HLO.Competency))
        catalog.add((objective, HLO.requiresCompetency, competency))
        catalog.add((competency, HLO.developsSkill, skill))
        resources[code] = []
        for index, (kind, duration, difficulty, quality, levels, prerequisite) in enumerate(VARIANTS, 1):
            node = EXT[f'resource/{code}-{index}']
            skill_iri = str(HLO[code])
            resource = Resource(
                id=str(node), title=f'{label} {kind}', skills=(skill_iri,), levels=levels,
                minutes=max(3, duration + rng.choice((-2, 0, 0, 2))),
                difficulty=difficulty, quality=quality, prerequisites=(skill_iri,) if prerequisite else (),
            )
            resources[code].append(resource)
            catalog.add((node, RDF.type, HLO.LearningResource))
            catalog.add((node, RDFS.label, Literal(resource.title, lang='en')))
            catalog.add((node, HLO.supportsObjective, objective))
            catalog.add((node, HLO.difficultyLevel, Literal(str(difficulty))))
            catalog.add((node, EXT.estimatedDurationMinutes, Literal(resource.minutes, datatype=XSD.integer)))
            for level in levels:
                catalog.add((node, HLO.recommendedFor, EXT[f'level/{level}']))

    order = list(labels)
    rng.shuffle(order)
    test_skills, validation_skills = set(order[:4]), set(order[4:8])
    splits = {name: [] for name in SPLITS}
    for code, label in labels.items():
        skill = str(HLO[code])
        for level_index, level in enumerate(LEVELS):
            for budget_index, minutes in enumerate(BUDGETS):
                context = {'level': level, 'minutes': minutes, 'location': 'Hospital', 'activity': 'Study'}
                gold = sorted(r.id for r in resources[code] if level in r.levels and r.minutes <= minutes)
                for index, phrasing in enumerate(PHRASINGS):
                    mastery = MASTERY[(index + level_index + budget_index) % len(MASTERY)]
                    state = {skill: mastery}
                    relevance = {}
                    for resource in resources[code]:
                        if not eligibility(resource, context, [skill], state):
                            distance = abs(resource.difficulty - (0.15 + 0.75 * mastery))
                            relevance[resource.id] = 3 if distance < 0.16 else 1 if distance < 0.4 else 0
                    if code in test_skills:
                        split = 'test_unseen_skill'
                    elif code in validation_skills:
                        split = 'validation'
                    else:
                        split = 'test_seen_skill' if index == len(PHRASINGS) - 1 else 'train'
                    splits[split].append({
                        'id': f'{code}-{level}-{minutes}-{index + 1}', 'family_id': code, 'data_status': 'synthetic',
                        'question': phrasing.format(s=label, l=level, m=minutes), 'phrasing': index + 1,
                        'context': context, 'skill': skill, 'skill_label': label,
                        'target': TARGET.format(code=code, level=level, minutes=minutes),
                        'sparql': template_query([skill], level, minutes), 'gold_resources': gold,
                        'learner_state': state, 'relevance': relevance,
                    })

    out = new_run(output)
    turtle = catalog.serialize(format='turtle', encoding='utf-8')
    (out / 'catalog.ttl').write_bytes(turtle.rstrip(b'\n') + b'\n')
    all_resources = [asdict(resource) for group in resources.values() for resource in group]
    write_json(out / 'resources.json', {'data_status': 'synthetic', 'resources': all_resources})
    write_json(out / 'aliases.json', {label.lower(): str(HLO[code]) for code, label in labels.items()})
    for name, rows in splits.items():
        write_jsonl(out / f'questions.{name}.jsonl', rows)
    manifest = {
        'data_status': 'synthetic', 'seed': seed, 'skills': len(labels), 'resources': len(all_resources),
        'catalog_triples': len(catalog), 'splits': {name: len(rows) for name, rows in splits.items()},
        'test_skills': sorted(test_skills), 'validation_skills': sorted(validation_skills),
        'empty_gold_questions': {name: sum(not row['gold_resources'] for row in rows) for name, rows in splits.items()},
    }
    write_json(out / 'manifest.json', manifest)
    return manifest
