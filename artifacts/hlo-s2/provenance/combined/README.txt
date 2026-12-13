HLO-S2 | Adapter evidence | 13 December 2026

The six adapters are new runs on a Tesla T4. Load the tokenizer and base model from google/mt5-small, then load one best_adapter folder with PEFT. Each folder includes the LoRA weights and configuration. The base model is external.

Resource_Slots    Direct and Agent, 8 epochs on 1,530 resource examples each.
Multi             Direct and Agent, 30 epochs on 1,922 parent and 1,530 resource examples each.
Extended_Requests Direct and Agent, 8 epochs on 1,530 original and 221 additional examples each. The extra scenarios cover multiple skills, incomplete constraints and controlled case descriptions.

Read resource_comparison.csv for the three routes. The original resource tests use synthetic requests for seen and held-out skills. Agent input includes the grounded skill code and label. A joint slot match requires all target fields. Retrieval metrics use the cases marked ready for retrieval. They measure agreement with the benchmark, not learner improvement. Multi/task_b_eval contains the original evaluation. Multi/resource_replay is a separate check using the same saved predictions.

Training logs are at the root of each run. Each arm includes epochs.csv, best_adapter and prediction files. Verification logs record sample generation after reloading the weights. Replay agreement measures reproducibility only.

C1_E0_Reevaluation contains a new parent evaluation using archived E0 weights. See protocol.json for provenance. No original C2 or C3 predictions were recovered. No scores are assigned to those runs.
