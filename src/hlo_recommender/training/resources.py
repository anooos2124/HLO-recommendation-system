"""Fit the direct or grounded mT5 LoRA route for resource slot generation."""

import csv
import math
from pathlib import Path
import random
from time import perf_counter

from rdflib import RDFS, URIRef

from ..data.resources import DATA, load_runtime, load_splits, parse_slots
from ..io import new_run, provenance, write_json, write_jsonl
from ..models.mt5 import dependencies


def resource_input(row, route, grounder):
    prefix = f"resource query: {row['question']}"
    if route == 'direct':
        return prefix
    grounded = grounder.skills(row['question'])
    if len(grounded) != 1:
        return prefix + ' | skill: none'
    iri = grounded[0]
    label = grounder.knowledge.schema.value(URIRef(iri), RDFS.label)
    return f"{prefix} | skill: {iri.rsplit('#', 1)[-1]} {label}"


def train_resources(runtime_config, output, *, route, data=DATA, allow_synthetic=False,
                    base='google/mt5-small', epochs=8, batch_size=16, seed=42):
    if not allow_synthetic:
        raise ValueError('Pass --allow-synthetic to train on the synthetic resource benchmark')
    if route not in ('direct', 'agent') or min(epochs, batch_size) <= 0:
        raise ValueError('Choose direct or agent and positive epoch and batch counts')
    data = Path(data)
    runtime = load_runtime(data, runtime_config)
    if runtime.data_status != 'synthetic':
        raise ValueError('Resource slot training requires the synthetic benchmark catalog')
    splits = load_splits(data)
    torch, tokenizer_cls, model_cls = dependencies()
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError('Install LoRA dependencies with pip install -e ".[model]" peft') from exc

    out = new_run(output)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = tokenizer_cls.from_pretrained(base)
    network = model_cls.from_pretrained(base)
    if network.config.model_type != 'mt5':
        raise ValueError('Resource slot training requires an mT5 base checkpoint')
    base_revision = getattr(network.config, '_commit_hash', None)
    model = get_peft_model(network, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=['q', 'v'], task_type='SEQ_2_SEQ_LM',
    )).to(device)
    trainable = [param for param in model.parameters() if param.requires_grad]
    trainable_count = sum(param.numel() for param in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    steps = epochs * math.ceil(len(splits['train']) / batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.10 * steps), steps)
    inputs = {row['id']: resource_input(row, route, runtime.grounder) for rows in splits.values() for row in rows}

    def batches(rows):
        for start in range(0, len(rows), batch_size):
            yield rows[start:start + batch_size]

    def encode(batch):
        return tokenizer(
            [inputs[row['id']] for row in batch], padding=True, truncation=True,
            max_length=128, return_tensors='pt',
        ).to(device)

    def loss_for(batch):
        targets = tokenizer(text_target=[row['target'] for row in batch], padding=True, return_tensors='pt').to(device)
        labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        loss = model(**encode(batch), labels=labels).loss
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite resource slot loss')
        return loss

    @torch.inference_mode()
    def predict(rows):
        model.eval()
        output = []
        for batch in batches(rows):
            tokens = model.generate(**encode(batch), max_new_tokens=24, num_beams=3, do_sample=False)
            output.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
        return output

    validation = splits['validation']
    adapter = out / 'best_adapter'
    best_loss, best_epoch = math.inf, None
    started = perf_counter()
    with (out / 'epochs.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_slot_em', 'seconds'])
        for epoch in range(1, epochs + 1):
            model.train()
            train = splits['train'][:]
            rng.shuffle(train)
            total_loss = 0.0
            for batch in batches(train):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                schedule.step()
                total_loss += loss.item() * len(batch)
            model.eval()
            with torch.inference_mode():
                validation_loss = sum(loss_for(batch).item() * len(batch) for batch in batches(validation)) / len(validation)
            validation_predictions = predict(validation)
            exact = sum(parse_slots(text) == parse_slots(row['target']) for row, text in zip(validation, validation_predictions))
            writer.writerow([epoch, total_loss / len(train), validation_loss, exact / len(validation), round(perf_counter() - started, 1)])
            stream.flush()
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                model.save_pretrained(adapter)
                tokenizer.save_pretrained(adapter)

    del loss, optimizer, schedule, trainable, model, network
    model = PeftModel.from_pretrained(model_cls.from_pretrained(base, revision=base_revision), adapter).to(device)
    for name, rows in splits.items():
        if name != 'train':
            write_jsonl(out / f'predictions.{name}.jsonl', (
                {'id': row['id'], 'route': route, 'input': inputs[row['id']], 'prediction': text}
                for row, text in zip(rows, predict(rows))
            ))
    files = {name: data / f'questions.{name}.jsonl' for name in splits}
    files['aliases'] = data / 'aliases.json'
    report = provenance(
        seed=seed, files=files, task='resource_slot_generation', data_status='synthetic', status='trained',
        route=route, base=base, base_revision=base_revision, epochs=epochs, batch_size=batch_size,
        trainable_parameters=trainable_count, best_epoch=best_epoch, best_validation_loss=best_loss,
        counts={name: len(rows) for name, rows in splits.items()},
    )
    write_json(out / 'config.json', report)
    return report
