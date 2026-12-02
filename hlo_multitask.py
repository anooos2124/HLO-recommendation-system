"""HLO-S2 unified multi-task study: ONE mT5-small + LoRA model per route trained jointly on
  task A  named direct parent  (data/ontology-derived, 1,922 / 642 / 642, family-disjoint)
  task B  learning-resource retrieval (data/resource_training, skill-disjoint; built if missing)
with the same optimiser, loss and schedule. Each task keeps its own instruction prefix, so the
model learns both mappings at once. One command builds the data, trains, evaluates both tasks
and writes a results manifest.

Run from the repository root (Colab GPU):
    python hlo_multitask.py --logs runs/multitask --epochs 30
"""
import argparse, json, math, random, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd() / 'src'))
sys.path.insert(0, str(Path.cwd() / 'resource_training'))
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:                                   # repository >= cfededb moved the study helpers
    from hlo_recommender.training import colab_study as base
except ImportError:
    import run_colab_study as base
import hlo_gpu_study as A                      # task A helpers (prompt, evaluate, link, paraphrases)
from hlo_recommender.data import validate_partitions
from hlo_recommender.io import read_jsonl, write_json, write_jsonl
from hlo_recommender.knowledge import Knowledge
from common import model_input as res_input    # task B helpers
from evaluate_resource_retrieval import evaluate_routes

SEED = 42
DEVICE = A.DEVICE
RES = Path('data/resource_training')
ONTO = 'data/ontology/HLO_Template_LLM.owl'
ROUTE_B = {'mt5_direct': 'direct', 'agent_mt5': 'agent'}


def generate(model, tok, texts, max_new=24, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, return_tensors='pt').to(DEVICE)
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=max_new, num_beams=3)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out


def run_arm(args, out, arm, S, B, kn, refs, cache, index):
    from peft import LoraConfig, TaskType, get_peft_model
    random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(args.base)
    net = AutoModelForSeq2SeqLM.from_pretrained(args.base).to(DEVICE)
    model = get_peft_model(net, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=['q', 'v'],
                                           r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05))
    trainable, total = model.get_nb_trainable_parameters()
    lim = args.limit or None
    # ---- joint training set: task A (reference_id prompts) + task B (route-specific prompts)
    a_rows = S['train'][:lim]
    b_rows = B['train'][:lim]
    pairs = [(A.prompt(r, arm, 'reference_id', index)[0], base.target(r), 'A') for r in a_rows]
    pairs += [(res_input(r, ROUTE_B[arm], B['aliases'], B['labels']), r['target'], 'B') for r in b_rows]
    src = tok([p[0] for p in pairs])['input_ids']; tgt = tok([p[1] for p in pairs])['input_ids']
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(pairs) / args.batch_size) * args.epochs; warm = max(1, round(.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else max(0, (steps - s) / max(1, steps - warm)))
    fit = dict(arm=arm, tasks=['named_direct_parent', 'resource_retrieval'], train_pairs=len(pairs),
               task_a_train=len(a_rows), task_b_train=len(b_rows), trainable_parameters=trainable,
               total_parameters=total, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
               rank=args.rank, alpha=args.alpha, dropout=0.05, warmup_fraction=0.1, optimizer_steps=steps,
               seed=SEED, device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None)
    write_json(out / 'fit_config.json', fit)
    va, vb = S['validation'][:lim], B['validation'][:lim]
    vb_in = [res_input(r, ROUTE_B[arm], B['aliases'], B['labels']) for r in vb]
    best, best_ep, best_state = -1.0, None, None
    for ep in range(1, args.epochs + 1):
        t0 = perf_counter(); model.train(); order = list(range(len(pairs))); rng.shuffle(order)
        la, lb = [], []
        for s in range(0, len(order), args.batch_size):
            it = order[s:s + args.batch_size]
            x = tok.pad({'input_ids': [src[i] for i in it]}, return_tensors='pt').to(DEVICE)
            y = tok.pad({'input_ids': [tgt[i] for i in it]}, return_tensors='pt')
            lab = y.input_ids.masked_fill(y.attention_mask == 0, -100).to(DEVICE)   # masked token CE
            opt.zero_grad(set_to_none=True)
            loss = model(**x, labels=lab).loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            share_a = sum(pairs[i][2] == 'A' for i in it) / len(it)
            la.append((float(loss.detach()), share_a))
        rec = dict(epoch=ep, train_loss=mean(l for l, _ in la), val_a_joint_exact=None, val_b_slot_em=None, val_mean=None)
        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            model.eval()
            pa = A.evaluate(model, tok, va, kn, refs, cache, arm, 'reference_id', index, 64)
            ma = A.summarize(pa)['joint_exact']
            pb = generate(model, tok, vb_in)
            mb = mean(float(p.strip() == r['target']) for p, r in zip(pb, vb))
            rec.update(val_a_joint_exact=ma, val_b_slot_em=mb, val_mean=(ma + mb) / 2)
            if rec['val_mean'] > best:
                best, best_ep = rec['val_mean'], ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
                model.save_pretrained(out / 'best_adapter', save_embedding_layers=False); tok.save_pretrained(out / 'best_adapter')
        rec['seconds'] = round(perf_counter() - t0, 2)
        base.append_csv(out / 'epochs.csv', rec)
        print(f'[multitask] {arm} epoch {ep}/{args.epochs} {json.dumps(rec)}', flush=True)
        if args.patience and best_ep and ep - best_ep >= args.patience and best >= 1.0: break
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in best_state: v.copy_(best_state[k].to(v.device))
    model.eval()
    res = {'best_epoch': best_ep, 'completed_epochs': ep, 'fit': fit, 'task_a': {}, 'task_b_predictions': {}}
    test = S['test'][:lim]
    for cond in ('reference_id', 'question_only', 'paraphrase'):
        rows = args.paraphrases if cond == 'paraphrase' else test
        p = A.evaluate(model, tok, rows, kn, refs, cache, arm, 'question_only' if cond == 'paraphrase' else cond, index, 64)
        write_jsonl(out / f'task_a_test.{cond}.jsonl', p); res['task_a'][cond] = A.summarize(p)
    for split in ('test_unseen_skill', 'test_seen_skill'):
        rows = B[split][:lim]
        xs = [res_input(r, ROUTE_B[arm], B['aliases'], B['labels']) for r in rows]
        ps = generate(model, tok, xs)
        write_jsonl(out / f'task_b_predictions.{split}.jsonl',
                    [{'id': r['id'], 'route': ROUTE_B[arm], 'input': x, 'prediction': p} for r, x, p in zip(rows, xs, ps)])
        res['task_b_predictions'][split] = {r['id']: p for r, p in zip(rows, ps)}
    write_json(out / 'metrics_task_a.json', {k: v for k, v in res.items() if k != 'task_b_predictions'})
    del model, net
    if DEVICE == 'cuda': torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--logs', type=Path, required=True)
    p.add_argument('--base', default='google/mt5-small')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=int, default=16)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--patience', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='smoke test: rows per split')
    p.add_argument('--arms', default='mt5_direct,agent_mt5')
    args = p.parse_args()
    args.logs.mkdir(parents=True, exist_ok=False)
    # ---- 1. data lifecycle (task B built from the ontology if absent)
    if not (RES / 'manifest.json').exists():
        subprocess.run([sys.executable, 'resource_training/build_resource_data.py', '--out', str(RES)], check=True)
    paths = {n: Path(f'data/ontology-derived/questions.{n}.jsonl') for n in ('train', 'validation', 'test')}
    S = {n: read_jsonl(q) for n, q in paths.items()}; validate_partitions(S)
    B = {n: read_jsonl(RES / f'questions.{n}.jsonl') for n in ('train', 'validation', 'test_unseen_skill', 'test_seen_skill')}
    B['aliases'] = json.loads((RES / 'aliases.json').read_text())
    kn = Knowledge.load(Path(ONTO), Path('data/development/catalog.ttl'))
    from rdflib import RDFS, URIRef            # skill labels come from the ontology itself
    B['labels'] = {i.split('#')[1]: str(kn.schema.value(URIRef(i), RDFS.label)) for i in B['aliases'].values()}
    refs = base.graph_sets(kn, S); index = A.label_index(kn); cache = {}
    labels = {r['family_id']: m[1] for r in S['test'] if (m := A.FORMS[0].fullmatch(A.TAG.sub('', r['question'])))}
    args.paraphrases = A.paraphrase_rows(S['test'][:args.limit or None], labels)
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), study='unified_multitask',
                 config={k: str(v) for k, v in vars(args).items() if k != 'paraphrases'},
                 task_a_splits={k: len(v) for k, v in S.items()}, paraphrase_cases=len(args.paraphrases),
                 task_b_splits={k: len(B[k]) for k in ('train', 'validation', 'test_unseen_skill', 'test_seen_skill')},
                 task_b_manifest=json.loads((RES / 'manifest.json').read_text()),
                 torch=torch.__version__, device=DEVICE, arms={})
    tpl = A.template_records(S['test'][:args.limit or None], kn, refs, cache)
    write_jsonl(args.logs / 'task_a_template.jsonl', tpl)
    state['task_a_template'] = A.summarize(tpl)
    # ---- 2. one joint training run per route
    preds_b = {s: {} for s in ('test_unseen_skill', 'test_seen_skill')}
    for arm in args.arms.split(','):
        folder = args.logs / arm; folder.mkdir()
        r = run_arm(args, folder, arm, S, B, kn, refs, cache, index)
        tb = r.pop('task_b_predictions')
        for s in preds_b: preds_b[s][ROUTE_B[arm]] = tb[s]
        state['arms'][arm] = r; write_json(args.logs / 'run.json', state)
    # ---- 3. evaluation of task B (template vs direct vs agent) on both test sets
    state['task_b'] = {s: evaluate_routes(RES, ONTO, s, preds_b[s], args.logs / 'task_b_eval') for s in preds_b}
    if set(args.arms.split(',')) == {'mt5_direct', 'agent_mt5'}:
        ld = lambda a, c: read_jsonl(args.logs / a / f'task_a_test.{c}.jsonl')
        state['task_a_paired'] = {c: A.paired_ci(ld('agent_mt5', c), ld('mt5_direct', c)) for c in ('reference_id', 'question_only', 'paraphrase')}
    state['finished_utc'] = datetime.now(timezone.utc).isoformat(); state['status'] = 'completed'
    write_json(args.logs / 'run.json', state)
    brief = {arm: {'task_a': {c: [v['joint_exact_count'], v['n'], round(v['joint_exact'], 4)] for c, v in r['task_a'].items()}}
             for arm, r in state['arms'].items()}
    brief['task_b'] = {s: {rt: {k: round(v[k], 4) for k in ('validity', 'joint_slot_em', 'set_f1', 'ndcg_at_k')}
                           for rt, v in e['routes'].items()} for s, e in state['task_b'].items()}
    print('RESULTS', json.dumps(brief, indent=1), flush=True)


if __name__ == '__main__':
    main()
