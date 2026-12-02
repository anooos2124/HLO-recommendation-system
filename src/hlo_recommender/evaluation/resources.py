"""Evaluate resource slots, executed resource sets and adaptive rankings."""

import json
import random
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from . import mean, ranking_metrics
from ..data.resources import DATA, TEST_SPLITS, load_runtime, load_splits, parse_slots
from ..io import new_run, provenance, read_jsonl, write_json, write_jsonl
from ..knowledge import HLO, template_query
from ..recommendation import rank

ROUTES = ('template', 'direct', 'agent')
METRICS = (
    'validity', 'joint_slot_em', 'slot_code_acc', 'slot_level_acc', 'slot_minutes_acc',
    'set_precision', 'set_recall', 'set_f1', 'exact_set_match',
    'top1', 'hit3', 'hit5', 'mrr', 'map_at_k', 'ndcg_at_k', 'precision_at_k',
)


def add_resource_arguments(cli, *, require_output=True):
    cli.add_argument('--data', type=Path, default=DATA, help='Resource benchmark directory')
    cli.add_argument('--output', '--out', type=Path, required=require_output, help='New evaluation output directory')
    cli.add_argument('--direct', type=Path, help='Direct training run with predictions for both splits')
    cli.add_argument('--agent', type=Path, help='Grounded training run with predictions for both splits')
    cli.add_argument('--bootstrap-samples', type=int, default=10_000)


def compare_sets(retrieved, gold):
    predicted, expected = set(retrieved), set(gold)
    hits = len(predicted & expected)
    if not predicted and not expected:
        return {'set_precision': 1.0, 'set_recall': 1.0, 'set_f1': 1.0, 'exact_set_match': True}
    return {
        'set_precision': hits / len(predicted) if predicted else 0.0,
        'set_recall': hits / len(expected) if expected else 0.0,
        'set_f1': 2 * hits / (len(predicted) + len(expected)),
        'exact_set_match': predicted == expected,
    }


def paired_bootstrap(records, routes, samples, seed):
    results = []
    for left, right in combinations(routes, 2):
        differences = Counter()
        counts = Counter()
        for row in records:
            skill = row['family_id']
            scores = row['routes']
            differences[skill] += int(scores[left]['joint_slot_em']) - int(scores[right]['joint_slot_em'])
            counts[skill] += 1
        skills = sorted(counts)
        rng = random.Random(seed)
        estimates = []
        for _ in range(samples):
            selected = rng.choices(skills, k=len(skills))
            estimates.append(sum(differences[skill] for skill in selected) / sum(counts[skill] for skill in selected))
        estimates.sort()
        results.append({
            'comparison': f'{left} - {right}', 'difference': sum(differences.values()) / len(records),
            'low': estimates[int(0.025 * (samples - 1))], 'high': estimates[int(0.975 * (samples - 1))],
        })
    return results


def evaluate_resources(runtime_config, output, *, data=DATA, direct=None, agent=None,
                       bootstrap_samples=10_000, development_metrics=None):
    if bootstrap_samples <= 0:
        raise ValueError('Bootstrap sample count must be positive')
    data = Path(data)
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    runtime = load_runtime(data, runtime_config)
    splits = load_splits(data)
    if runtime.data_status != 'synthetic' or manifest['data_status'] != runtime.data_status:
        raise ValueError('The resource benchmark requires a synthetic catalog and manifest')
    skill_codes = {row['family_id'] for rows in splits.values() for row in rows}
    sources = {route: Path(path) for route, path in [('direct', direct), ('agent', agent)] if path is not None}
    cutoff = runtime.config['top_k']
    files = {
        'manifest': manifest_path, 'ontology': runtime.knowledge.ontology, 'runtime_config': runtime_config,
        **{name: data / filename for name, filename in [('catalog', 'catalog.ttl'), ('resources', 'resources.json'), ('aliases', 'aliases.json')]},
    }

    @lru_cache(maxsize=None)
    def execute(code, level, minutes):
        # Only the shared template with a known code and validated slots runs against this local graph.
        query = template_query([str(HLO[code])], level, minutes)
        return sorted(str(row[0]) for row in runtime.knowledge.graph.query(query))

    summaries, details = {}, []
    for split in TEST_SPLITS:
        rows = splits[split]
        files[split] = data / f'questions.{split}.jsonl'
        predictions = {}
        for route, directory in sources.items():
            path = directory / f'predictions.{split}.jsonl'
            predicted = read_jsonl(path)
            mapping = {row['id']: row['prediction'] for row in predicted}
            if (len(mapping) != len(predicted) or set(mapping) != {row['id'] for row in rows}
                    or any(row.get('route', route) != route for row in predicted)):
                raise ValueError(f'Expected exactly one {route} prediction per question in {path}')
            files[f'{route}.{split}'] = path
            predictions[route] = mapping

        records = []
        for row in rows:
            context = row['context']
            expected = parse_slots(row['target'])
            gold = row['gold_resources']
            if gold != execute(expected['code'], expected['level'], expected['minutes']):
                raise ValueError(f"Reference resource IDs differ from SPARQL results for {row['id']}")
            grounded = runtime.grounder.skills(row['question'])
            grounded_code = grounded[0].removeprefix(str(HLO)) if len(grounded) == 1 else None
            results = {}
            for route in ('template', *predictions):
                if route == 'template':
                    raw = None
                    slots = {'code': grounded_code, 'level': context['level'], 'minutes': context['minutes']} if grounded_code else None
                else:
                    raw = predictions[route][row['id']]
                    slots = parse_slots(raw)

                retrieved = []
                if slots is None:
                    status = 'unsupported_query'
                elif slots['code'] not in skill_codes or (route == 'agent' and slots['code'] != grounded_code):
                    status = 'unknown_class'
                else:
                    retrieved = execute(slots['code'], slots['level'], slots['minutes'])
                    status = 'accepted' if retrieved == gold else 'wrong_answer'
                ranked = rank(
                    [runtime.by_id[iri] for iri in retrieved], context, [row['skill']],
                    row['learner_state'], runtime.config['weights'], top_k=cutoff,
                    initial_mastery=runtime.config['bkt']['initial'],
                )
                ids = [item['resource_id'] for item in ranked['ranked']]
                results[route] = {
                    'prediction': raw, 'slots': slots, 'status': status, 'retrieved': retrieved, 'ranked_ids': ids,
                    'validity': slots is not None, 'joint_slot_em': slots == expected,
                    **{f'slot_{key}_acc': slots is not None and slots[key] == value for key, value in expected.items()},
                    **compare_sets(retrieved, gold), **ranking_metrics(ids, row['relevance'], k=cutoff),
                }
            records.append({'id': row['id'], 'split': split, 'family_id': row['family_id'], 'gold': gold, 'routes': results})

        summaries[split] = {
            'questions': len(records), 'skill_families': len({row['family_id'] for row in records}),
            'routes': {
                route: {
                    'status': 'evaluated',
                    'metrics': {metric: mean(row['routes'][route][metric] for row in records) for metric in METRICS},
                    'outcomes': dict(Counter(row['routes'][route]['status'] for row in records)),
                } if route == 'template' or route in predictions else {'status': 'predictions_unavailable'}
                for route in ROUTES
            },
            'paired_bootstrap_joint_slot_em': paired_bootstrap(records, ('template', *predictions), bootstrap_samples, manifest['seed']),
        }
        details.extend(records)

    report = provenance(
        seed=manifest['seed'], files=files, task='synthetic_resource_retrieval', data_status='synthetic',
        scope='Synthetic catalog, scripted mastery snapshots and rule-generated relevance grades',
        template_inputs='Skill from the alias grounder. Level and minutes from structured context.',
        neural_inputs={'direct': 'Question text', 'agent': 'Question text and grounded skill code and label'},
        catalog_resources=len(runtime.resources), top_k=cutoff, splits=summaries,
        bootstrap={'samples': bootstrap_samples, 'resampling_unit': 'skill_family', 'confidence_level': 0.95},
    )
    out = new_run(output)
    if development_metrics is not None:
        development_metrics = Path(development_metrics)
        report['development_bkt_results'] = {
            'metrics': str(development_metrics),
            'scope': 'Synthetic development cases with a named-parent gate and a BKT integration trace',
        }
    write_jsonl(out / 'per_question.jsonl', details)
    write_json(out / 'results.json', report)
    return report
