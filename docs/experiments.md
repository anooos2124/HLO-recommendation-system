# Experimental Protocol

1. Fix ontology, catalog, aliases, data partitions and random seeds.
2. Review question-SPARQL pairs and reference executions. Reserve query families for validation and testing.
3. Select mT5 settings on validation execution F1 for nonempty references. Report empty-reference cases separately.
4. Fit BKT by bounded maximum likelihood on training assessment sequences. Evaluate next-response log loss, Brier score, AUC and calibration on separate learners.
5. Compare template/static, template/adaptive, mT5/static and mT5/adaptive arms on identical test records. The two adaptation arms for each generator share retrieval outputs and eligibility rules.
6. Report Top-1, Hit@3, Hit@5, MRR@k, MAP@k, NDCG@k and Precision@k. Bootstrap by question family. Family-level intervals from the small development set are integration diagnostics.
7. Evaluate learner outcomes separately using independent pre/post tasks and a prespecified controlled design. Retrieval and ranking results do not estimate learning gains.

The default experiment runs template/static and template/adaptive. Selecting `both` requires a trained mT5 checkpoint; a missing model never triggers baseline substitution.

The supplied historical ontology checks and article ranking metrics describe different tasks. Preserve their original definitions and do not combine their percentages with neural query accuracy.

Optional policy experiments use Dueling Double DQN on recorded transitions with episode-disjoint validation. Define the behavior policy, action masks and reward before collection. Prospective or justified off-policy evaluation is required to estimate policy benefit.

## Synthetic resource retrieval

The resource benchmark uses the ontology's `LearningResource → LearningObjective → Competency → ClinicalSkill` chain. The seed-42 split has 1,530 training questions for 17 skills, 432 validation questions for four other skills, 432 unseen-skill test questions for another four skills, and 306 seen-skill test questions with phrasing held out from training. Resources, mastery snapshots and relevance grades are synthetic. [Split manifest](../data/resource_training/manifest.json)

The template reads the skill from the ontology alias linker and the level and time limit from structured context. The direct mT5 route sees the question. The agent mT5 route also sees the grounded skill code and label and rejects predicted skill codes that conflict with grounding. Validated slots are compiled through the same HLO SPARQL template. The ranker uses the case context and scripted mastery for all three routes. Joint slot exact match comparisons use paired bootstrap intervals by skill family. Interpret the unseen-skill intervals as descriptive given the four held-out skills.

To regenerate the bundled data and train both routes with mT5-small and LoRA, run the following commands from the repository root. The trainer selects the adapter with the lowest validation loss and generates predictions for both test splits.

```bash
hlo data resources --output artifacts/resource_training
pip install -e ".[model]" peft
hlo train resources --route direct --allow-synthetic --output artifacts/resource-direct
hlo train resources --route agent --allow-synthetic --output artifacts/resource-agent
hlo evaluate resources --direct artifacts/resource-direct --agent artifacts/resource-agent --output artifacts/evaluation/resource-comparison
```

The training and evaluation commands use the bundled data by default. Pass `--data artifacts/resource_training` to use the regenerated dataset. The checked-in report contains measured template results and marks the two mT5 routes as awaiting predictions. To include a reference to the development BKT check, pass `--run <completed-named-parent-run>` and `--output <new-output-directory>` to `evaluate_resource_routes_BKT.py`. [Benchmark results](../examples/results/resource_retrieval/results.json)
