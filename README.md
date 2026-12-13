# HLO Recommender

Research implementation of ontology-grounded mT5 query generation, BKT mastery tracking, gap detection, and context-aware resource ranking.

## HLO-S2 review

[Compare the three routes](results/hlo-s2/resource_comparison.csv) · [Inspect the six adapters](artifacts/hlo-s2/README.md) · [Download the packages](Notebook/Evaluation/HLO-S2_Weights_and_Logs.ipynb)

| Experiment | Direct mT5 | Agent + mT5 | Evaluation |
|---|---|---|---|
| Resource Slots | [Weights](artifacts/hlo-s2/resource_slots/direct/best_adapter) | [Weights](artifacts/hlo-s2/resource_slots/agent/best_adapter) | [Resource tests](artifacts/hlo-s2/resource_slots/evaluation) |
| Multitask | [Weights](artifacts/hlo-s2/multitask/mt5_direct/best_adapter) | [Weights](artifacts/hlo-s2/multitask/agent_mt5/best_adapter) | [Resource tests](artifacts/hlo-s2/multitask/task_b_eval) |
| Extended requests | [Weights](artifacts/hlo-s2/extended_requests/direct/best_adapter) | [Weights](artifacts/hlo-s2/extended_requests/agent/best_adapter) | [Context tests](artifacts/hlo-s2/extended_requests/context_eval) |

[Parent retrieval](artifacts/hlo-s2/c1_e0) is reported separately. The resource tests use synthetic requests. The agent receives ontology grounding, which affects the comparison with the direct route.

![Architecture](docs/architecture.png)

## Setup

```bash
python -m venv .venv
python -m pip install -e .
python -m unittest discover -s tests -v
hlo inspect
```

Activate the environment before installation. Use `pip install -e ".[model]"` for mT5 and Dueling Double DQN.

## Data

Each dataset has its own directory under `data/`. The data index explains which files to use for development, ontology-parent retrieval, and resource retrieval. [Data index](data/README.md)

```bash
hlo data validate --directory data/development
hlo data validate --directory data/resource_training
```

## Training

```bash
hlo download --model google/mt5-small --output artifacts/base/mt5-small
hlo train mt5 --config configs/mt5.toml
hlo train bkt --config configs/bkt.toml
hlo train policy --config configs/policy.toml
```

Research configurations expect reviewed files under `data/reviewed`. To test training on synthetic examples:

```bash
hlo train mt5 --config configs/mt5.development.toml --allow-synthetic --check-only
hlo train mt5 --config configs/mt5.development.toml --allow-synthetic
hlo train bkt --config configs/bkt.development.toml --allow-synthetic
```

Check the bundled ontology-parent data before training with `hlo train mt5 --config configs/mt5.toml --ontology-data data/ontology-derived --check-only`.

The resource benchmark has direct and ontology-grounded mT5 routes. [Resource training protocol](docs/experiments.md#synthetic-resource-retrieval) · [Training notebooks](Notebook/Training)

## Evaluation

```bash
hlo evaluate queries --generator mt5 --checkpoint artifacts/mt5/run-001/checkpoint --data data/reviewed/questions.test.jsonl --output artifacts/evaluation/queries-001
hlo evaluate bkt --model artifacts/bkt/run-001/model.json --data data/reviewed/assessments.test.jsonl --output artifacts/evaluation/bkt-001
hlo experiment --config configs/experiment.toml --generator both --checkpoint artifacts/mt5/run-001/checkpoint --output artifacts/experiments/mt5-001
```

Use a new output directory for each run. Checkpoints, histories, predictions, metrics, input hashes and environment versions are saved together.

### Resource retrieval

The bundled synthetic benchmark covers 25 skills, 150 resources and 2,700 questions. The resource evaluator reports slot, retrieval and ranking metrics for both test splits in one `results.json`, with one trace per question in `per_question.jsonl`. [Executed template results](examples/results/resource_retrieval/results.json)

```bash
hlo evaluate resources --output artifacts/evaluation/resource-template
```

## Recommendation

```bash
hlo demo --output artifacts/demo/run-001
hlo recommend --generator template --question "Find resources for arterial blood gas interpretation" --level Junior --minutes 15
```

The template generator is an explicit baseline. mT5 inference requires a fine-tuned checkpoint.

## Layout

```text
data/                            Datasets, source ontology and reference evidence
src/hlo_recommender/data/         Dataset generation and validation
src/hlo_recommender/training/     BKT, mT5, policy and Colab study workflows
src/hlo_recommender/evaluation/   Metrics, experiments and resource route evaluation
src/hlo_recommender/models/       Shared model definitions and inference
configs/                         Runtime, training and experiment settings
Notebook/                        Notebooks grouped by workflow stage
tools/                           Training and experiment drivers
examples/results/                Saved example evaluations
artifacts/hlo-s2/                Trained adapters, epoch histories and prediction traces
results/hlo-s2/                  Cross-route resource comparison
tests/                           Functional and methodological checks
```

The ontology is preserved byte for byte. The resource catalog is separate and uses a declared duration extension. Development data and saved development results are synthetic. Six LoRA adapters are included. Load the base model and tokenizer from `google/mt5-small`. Dueling Double DQN is an optional transition-based experiment and is not enabled in the default recommendation pipeline.

## Documentation

[Research Methodology](docs/methodology.md) · [Data Contracts](docs/data_contracts.md) · [Experimental Protocol](docs/experiments.md) · [Notebook Workflows](Notebook/README.md) · [Duplication Audit](docs/duplication-audit.md)
