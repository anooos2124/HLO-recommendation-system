# HLO-S2 trained adapters

[Comparison CSV](../../results/hlo-s2/resource_comparison.csv) · [Export notebook](../../Notebook/Evaluation/HLO-S2_Weights_and_Logs.ipynb) · [Replay logs](verification) · [Checksums](SHA256SUMS.txt)

## Review the runs

Each route folder contains a `best_adapter` directory, an epoch history and individual predictions. Each study has its own training log. The two multitask routes each use a single adapter for both tasks.

| Study | Training examples per route | Epochs | Direct | Agent | Log |
|---|---:|---:|---|---|---|
| Resource Slots | 1,530 | 8 | [Epoch 4](resource_slots/direct) | [Epoch 7](resource_slots/agent) | [Training](resource_slots/training.log) |
| Multitask | 1,922 parent + 1,530 resource | 30 | [Epoch 10](multitask/mt5_direct) | [Epoch 10](multitask/agent_mt5) | [Training](multitask/training.log) |
| Extended requests | 1,530 original + 221 additional | 8 | [Epoch 2](extended_requests/direct) | [Epoch 8](extended_requests/agent) | [Training](extended_requests/training.log) |

## Joint slot matches

A match requires the correct skill or skill set, level and time. Seen and held-out refer to skills in the resource training split. The multitask parent examples may also contain labels for held-out skills. The template uses structured fields, Direct receives a question, and Agent receives the question with ontology-linked skill information.

| Evaluation | Resource skills | Template | Direct | Agent |
|---|---|---:|---:|---:|
| [Resource Slots](resource_slots/evaluation) | Seen | 306/306 | 18/306 | 306/306 |
| [Resource Slots](resource_slots/evaluation) | Held out | 432/432 | 0/432 | 432/432 |
| [Multitask](multitask/task_b_eval) | Seen | 306/306 | 110/306 | 306/306 |
| [Multitask](multitask/task_b_eval) | Held out | 432/432 | 0/432 | 432/432 |
| [Extended on original requests](extended_requests/evaluation) | Seen | 306/306 | 20/306 | 306/306 |
| [Extended on original requests](extended_requests/evaluation) | Held out | 432/432 | 0/432 | 432/432 |
| [Extended on context requests](extended_requests/context_eval) | Seen | 221/221 | 0/221 | 171/221 |
| [Extended on context requests](extended_requests/context_eval) | Held out | 52/52 | 0/52 | 40/52 |

The [context set](../../data/hlo-s2/context) includes multi-skill requests, missing constraints and controlled case descriptions. Only requests with enough information for retrieval contribute to set F1 and nDCG. The [original benchmark](../../data/resource_training) and the extension are synthetic. These scores do not measure resident learning.

[C1](c1_e0/protocol.json) re-evaluates the archived [E0 parent weights](../../logs/hlo_three_20261129T191321Z). The [C1 comparison](c1_e0/comparison.csv) separates reference IDs, questions alone and paraphrases. Original C2 and C3 predictions were unavailable.

## Verify and export

Run from the repository root with Python 3.11 or later. Choose a new output directory. The commands verify the evidence and rebuild the original packages without training.

```bash
python tools/hlo_evidence.py
python tools/hlo_evidence.py --export ../hlo-s2-downloads
```

The [archive index](archives.json) maps the original filenames to this layout. Original package manifests are preserved in [provenance](provenance). The [multitask replay](multitask/resource_replay) evaluates the saved predictions again. It is part of the same experiment.

## Load a checkpoint

Install the model dependencies and PEFT, then select a route. Use the matching input format from its prediction files.

```bash
python -m pip install -e ".[model]" peft==0.17.1
```

```python
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

base = "google/mt5-small"
tokenizer = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(
    AutoModelForSeq2SeqLM.from_pretrained(base),
    "artifacts/hlo-s2/resource_slots/agent/best_adapter",
).eval()
```
