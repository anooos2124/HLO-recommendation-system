# Data

[Extended HLO-S2 requests](hlo-s2/context) add synthetic multi-skill, incomplete and case-based questions. [Study guide](../artifacts/hlo-s2/README.md)

For resource retrieval, use the catalog, aliases and question splits from the same dataset. Training configurations select the dataset that matches the experiment. [Data contracts](../docs/data_contracts.md)

| Directory | Contents | Workflow |
|---|---|---|
| [`ontology/`](ontology/) | Original HLO OWL schema and source digest | Shared ontology |
| [`development/`](development/) | 30 synthetic resources, aliases, 45 questions, and 1,600 assessment events | Local integration, BKT and recommendation |
| [`ontology-derived/`](ontology-derived/) | 3,206 question–SPARQL pairs for named direct parent classes and their runtime configuration | Ontology-parent retrieval |
| [`resource_training/`](resource_training/) | 150 synthetic resources across 25 skills, aliases, and 2,700 questions | Resource slot training and retrieval evaluation |
| [`reference/`](reference/) | Preserved ontology checks and reported ranking figures | Historical comparison |
| `reviewed/` | Local reviewed questions, assessments and policy transitions when available | Research training |

The standard datasets use `train`, `validation` and `test` splits. The resource benchmark uses two test splits. `test_unseen_skill` holds out skills, while `test_seen_skill` holds out phrasings of training skills. The dataset manifests record the split sizes. [Development manifest](development/manifest.json) · [Ontology-derived manifest](ontology-derived/manifest.json) · [Resource benchmark manifest](resource_training/manifest.json)

Run these commands from the repository root to validate the bundled datasets and regenerate the resource benchmark in a separate directory.

```bash
hlo data validate --directory data/development
hlo data validate --directory data/ontology-derived
hlo data validate --directory data/resource_training
hlo data resources --output artifacts/resource_training
```

The generators and dataset validation live in the data package. Saved evaluations live with the example results. [Data source code](../src/hlo_recommender/data/) · [Example results](../examples/results/)
