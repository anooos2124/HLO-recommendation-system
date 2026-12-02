"""Validate the files in a project dataset directory."""

from pathlib import Path

from . import validate_events, validate_partitions
from .resources import TEST_SPLITS, load_runtime, load_splits
from ..io import read_jsonl


def validate_directory(directory, runtime_config):
    directory = Path(directory)
    if any((directory / f'questions.{name}.jsonl').exists() for name in TEST_SPLITS):
        splits = load_splits(directory)
        runtime = load_runtime(directory, runtime_config)
        if runtime.data_status != 'synthetic':
            raise ValueError('The resource benchmark requires a synthetic catalog')
        return {
            'status': 'passed',
            'questions': {
                name: {'records': len(rows), 'families': len({row['family_id'] for row in rows})}
                for name, rows in splits.items()
            },
            'resources': len(runtime.resources),
        }

    names = ('train', 'validation', 'test')
    questions = validate_partitions({name: read_jsonl(directory / f'questions.{name}.jsonl') for name in names})
    event_paths = [directory / f'assessments.{name}.jsonl' for name in names]
    if all(path.exists() for path in event_paths):
        seen = set()
        for path in event_paths:
            events = read_jsonl(path)
            validate_events(events)
            learners = {row['learner_id'] for row in events}
            if learners & seen:
                raise ValueError('Learner leakage in assessment partitions')
            seen.update(learners)
    return {'status': 'passed', 'questions': questions}
