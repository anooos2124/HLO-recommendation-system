"""Paired HLO study using the repository's named-parent ontology benchmark."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, pstdev
import subprocess
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdflib import RDF, RDFS, OWL, URIRef
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from hlo_recommender.data import validate_partitions
from hlo_recommender.io import read_jsonl, write_json, write_jsonl
from hlo_recommender.knowledge import HLO, Knowledge
from hlo_recommender.ontology_data import class_iri, ontology_query, BODY

ROOT = Path.cwd()
TASK = "named_direct_parent_retrieval"
ARMS = ("agent_template", "mt5_direct", "agent_mt5")
SEED = 42
LABELS = ("Agent + SPARQL template", "mT5 + SPARQL", "Agent + mT5 + SPARQL")
PREFIX = f"PREFIX h: <{HLO}>\nPREFIX r: <{RDFS}>\n"
BODY_FMT = "SELECT DISTINCT ?parent WHERE {{ h:{term} r:subClassOf ?parent . FILTER(isIRI(?parent)) }}"
PATTERN = re.compile(r"^SELECTDISTINCT\?parentWHERE\{h:([A-Za-z0-9_]+)r:subClassOf\?parent\.FILTER\(isIRI\(\?parent\)\)\}$")
LEXICAL_QUERY = re.compile(r"SELECT DISTINCT parent WHERE hlo ([A-Za-z0-9_]+) SUBCLASS parent FILTER IRI")


def compact(query):
    return re.sub(r"\s+", "", query)


def decode(text):
    match = LEXICAL_QUERY.fullmatch(" ".join(text.split()))
    return BODY_FMT.format(term=match[1]) if match else ""


def score(retrieved, gold):
    return 2 * len(retrieved & gold) / (len(retrieved) + len(gold)) if retrieved or gold else 1.0


def append_csv(path, row):
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def graph_sets(knowledge, splits):
    subjects = {class_iri(row["question"]) for rows in splits.values() for row in rows}
    expected = {
        str(term).split("#")[-1]: {str(v) for v in knowledge.schema.objects(term, RDFS.subClassOf) if isinstance(v, URIRef)}
        for term in subjects
    }
    for rows in splits.values():
        for row in rows:
            term = class_iri(row["question"])
            key = str(term).split("#")[-1]
            assert expected[key] and row["sparql"] == ontology_query(term)
    return expected


def example(row, agent):
    question = row["question"]
    if agent:
        question = re.sub(r"\s*\[HLO:[A-Za-z0-9_]+\]$", "", question)
        focus = str(class_iri(row["question"])).split("#")[-1]
        return f"Generate a SPARQL named-parent query. Grounded HLO class: {focus}. Question: {question}"
    return f"Generate a SPARQL named-parent query. Question: {question}"


def target(row):
    term = str(class_iri(row["question"])).split("#")[-1]
    return f"SELECT DISTINCT parent WHERE hlo {term} SUBCLASS parent FILTER IRI"


def run_case(raw, row, knowledge, references, cache, *, grounded):
    term = str(class_iri(row["question"])).split("#")[-1]
    if raw is None:
        query = ontology_query(HLO[term], BODY)
        projected = term
    else:
        body = decode(raw)
        match = PATTERN.fullmatch(compact(body))
        if not match:
            return False, 0.0, False, None, [], "unsupported_query"
        projected = match[1]
        if (HLO[projected], RDF.type, OWL.Class) not in knowledge.schema:
            return False, 0.0, False, None, [], "unknown_class"
        if grounded and projected != term:
            return False, 0.0, False, None, [], "grounding_conflict"
        query = PREFIX + BODY_FMT.format(term=projected)
    if query not in cache:
        cache[query] = {str(item[0]) for item in knowledge.schema.query(query)}
    values = cache[query]
    return True, score(values, references[term]), values == references[term], query, sorted(values), None


def summarize(records):
    metrics = {
        key: mean(float(row[key]) for row in records)
        for key in ("valid", "answer_f1", "exact_match")
    }
    metrics["answer_f1_std"] = pstdev(row["answer_f1"] for row in records)
    metrics["n"] = len(records)
    metrics["families"] = len({row["family_id"] for row in records})
    return metrics


def inspect_predictions(model, tokenizer, rows, knowledge, references, cache, arm, batch_size):
    grounded = arm == "agent_mt5"
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        started = perf_counter()
        if model is None:
            candidates = [[None] for _ in batch]
        else:
            text = [example(row, grounded) for row in batch]
            inputs = tokenizer(text, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=32, num_beams=3, num_return_sequences=3)
            decoded = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            candidates = [decoded[index:index + 3] for index in range(0, len(decoded), 3)]
        generation_ms = (perf_counter() - started) * 1000 / len(batch)
        for row, choices in zip(batch, candidates):
            for raw in choices:
                valid, answer_f1, exact, query, values, error = run_case(raw, row, knowledge, references, cache, grounded=grounded)
                if valid:
                    break
            outputs.append(dict(id=row["id"], family_id=row["family_id"], valid=valid,
                                answer_f1=answer_f1, exact_match=exact, query=query,
                                answer=values, error=error, candidates=choices,
                                batch_generation_ms_per_case=generation_ms))
    return outputs


def train(base, out, arm, splits, knowledge, references, cache, epochs, batch_size):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    randomizer = random.Random(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("A Colab GPU is required.")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    network = AutoModelForSeq2SeqLM.from_pretrained(base, local_files_only=True)
    network.cuda()
    from peft import LoraConfig, TaskType, get_peft_model
    model = get_peft_model(network, LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q", "v"], r=8, lora_alpha=16, lora_dropout=0.05
    ))
    trainable, total = model.get_nb_trainable_parameters()
    write_json(out / "fit_config.json", {
        "training_parameters": trainable, "total_parameters": total, "seed": SEED,
        "epochs": epochs, "batch_size": batch_size, "validation_epochs": "1 and multipliers of 5 and final",
        "adapters": {"rank": 8, "alpha": 16, "target": ["q", "v"], "dropout": 0.05},
        "learning_rate": 5e-5, "weight_decay": 0.01, "warmup_fraction": 0.1,
        "precision": "float32", "generation_beams": 3
    })
    train_rows = splits["train"]
    texts = [example(row, arm == "agent_mt5") for row in train_rows]
    targets = [target(row) for row in train_rows]
    source_ids = tokenizer(texts)["input_ids"]
    target_ids = tokenizer(targets)["input_ids"]
    if any(tokenizer.unk_token_id in row for row in target_ids):
        raise RuntimeError("Tokenizer cannot encode a target query.")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5, weight_decay=0.01)
    steps = math.ceil(len(train_rows) / batch_size) * epochs
    warmup = max(1, round(steps * 0.1))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: step / warmup if step < warmup else max(0, (steps - step) / max(1, steps - warmup))
    )
    best = -1.0
    best_epoch = None
    best_state = None
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        order = list(range(len(train_rows)))
        randomizer.shuffle(order)
        losses = []
        for start in range(0, len(order), batch_size):
            items = order[start:start + batch_size]
            inputs = tokenizer.pad({"input_ids": [source_ids[i] for i in items]}, return_tensors="pt").to("cuda")
            labels = tokenizer.pad({"input_ids": [target_ids[i] for i in items]}, return_tensors="pt")
            labels = labels.input_ids.masked_fill(labels.attention_mask == 0, -100).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(float(loss.detach()))
        valid = {}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            model.eval()
            predictions = inspect_predictions(model, tokenizer, splits["validation"], knowledge, references, cache, arm, batch_size)
            valid = summarize(predictions)
            if valid["answer_f1"] > best:
                best, best_epoch = valid["answer_f1"], epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.named_parameters() if value.requires_grad}
                model.save_pretrained(out / "best_adapter", save_embedding_layers=False)
                tokenizer.save_pretrained(out / "best_adapter")
                write_jsonl(out / "best_validation_predictions.jsonl", predictions)
        record = dict(epoch=epoch, train_loss=mean(losses), validation_answer_f1=valid.get("answer_f1"),
                      validation_exact_match=valid.get("exact_match"), validation_valid_rate=valid.get("valid"),
                      seconds=round(perf_counter() - started, 2))
        append_csv(out / "epochs.csv", record)
        print(f"{arm} epoch {epoch}/{epochs}  {json.dumps(record)}", flush=True)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name in best_state:
                value.copy_(best_state[name])
    model.eval()
    predictions = inspect_predictions(model, tokenizer, splits["test"], knowledge, references, cache, arm, batch_size)
    write_jsonl(out / "test_predictions.jsonl", predictions)
    write_json(out / "metrics.json", {**summarize(predictions), "best_epoch": best_epoch, "completed_epochs": epochs})
    del model, network
    torch.cuda.empty_cache()


def group_interval(records, baseline, repeats=2000):
    families = {}
    for row, ref in zip(records, baseline, strict=True):
        if row["id"] != ref["id"]:
            raise ValueError("Paired record order mismatch.")
        families.setdefault(row["family_id"], []).append(row["answer_f1"] - ref["answer_f1"])
    rng = random.Random(SEED)
    keys = sorted(families)
    estimates = sorted(mean(value for key in rng.choices(keys, k=len(keys)) for value in families[key]) for _ in range(repeats))
    return [estimates[int(0.025 * repeats)], estimates[int(0.975 * repeats) - 1]]


def plots(out, metrics):
    colors = {"mt5_direct": "#347dbb", "agent_mt5": "#008574"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm, label in zip(ARMS[1:], LABELS[1:]):
        path = out / arm / "epochs.csv"
        if not path.exists():
            continue
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        color = colors[arm]
        axes[0].plot([int(row["epoch"]) for row in rows], [float(row["train_loss"]) for row in rows], label=label, color=color)
        val = [row for row in rows if row["validation_answer_f1"]]
        axes[1].plot([int(row["epoch"]) for row in val], [float(row["validation_answer_f1"]) for row in val], label=label, color=color, marker="o", markersize=3)
    for axis, name in zip(axes, ("Training loss", "Validation answer F1")):
        axis.set(xlabel="Epoch", ylabel=name)
        axis.grid(alpha=.2)
        if axis.lines:
            axis.legend()
    fig.savefig(out / "training.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    entries = [(label, metrics[key]["answer_f1"]) for key, label in zip(ARMS, LABELS) if key in metrics]
    ax.barh([label for label, _ in entries], [v for _, v in entries], color="#188072")
    ax.set(xlim=(0, 1.06), xlabel="Mean answer F1 on 642 held-out ontology questions")
    for i, (_, value) in enumerate(entries):
        ax.text(value + .012, i, f"{value:.3f}", va="center")
    ax.invert_yaxis()
    fig.savefig(out / "held_out_f1.png", dpi=190)
    plt.close(fig)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--logs", type=Path, required=True)
    args.add_argument("--base", type=Path, default=Path("artifacts/base/mt5-small"))
    args.add_argument("--epochs", type=int, default=100)
    args.add_argument("--batch-size", type=int, default=32)
    args.add_argument("--baseline-only", action="store_true")
    options = args.parse_args()
    options.logs.mkdir(parents=True, exist_ok=False)
    paths = {name: ROOT / f"data/ontology-derived/questions.{name}.jsonl" for name in ("train", "validation", "test")}
    splits = {name: read_jsonl(path) for name, path in paths.items()}
    validate_partitions(splits)
    if any(row["data_status"] != "ontology_derived" for rows in splits.values() for row in rows):
        raise ValueError("Expected questions derived from the checked-in HLO ontology.")
    knowledge = Knowledge.load(ROOT / "data/ontology/HLO_Template_LLM.owl", ROOT / "data/development/catalog.ttl")
    references = graph_sets(knowledge, splits)
    cache = {}
    state = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "task": TASK,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "ontology_sha256": knowledge.ontology_sha256, "splits": {key: len(value) for key,value in splits.items()},
        "split_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "planned_epochs_per_neural_arm": options.epochs, "arms": {},
    }
    write_json(options.logs / "run.json", state)
    try:
        for arm in ARMS[:1] if options.baseline_only else ARMS:
            folder = options.logs / arm
            folder.mkdir()
            if arm == "agent_template":
                baseline = inspect_predictions(None, None, splits["test"], knowledge, references, cache, arm, 32)
                write_jsonl(folder / "test_predictions.jsonl", baseline)
                write_json(folder / "metrics.json", summarize(baseline))
            else:
                train(options.base, folder, arm, splits, knowledge, references, cache, options.epochs, options.batch_size)
            state["arms"][arm] = json.loads((folder / "metrics.json").read_text())
            if arm != "agent_template":
                rows = read_jsonl(folder / "test_predictions.jsonl")
                state["arms"][arm]["paired_f1_difference_ci95"] = group_interval(rows, baseline)
            write_json(options.logs / "run.json", state)
            print(f"COMPLETED_ARM {arm} {state['arms'][arm]}", flush=True)
        state["status"] = "baseline_completed" if options.baseline_only else "completed"
    except BaseException as exc:
        state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(options.logs / "run.json", state)
        if state["arms"]:
            plots(options.logs, state["arms"])


if __name__ == "__main__":
    main()
