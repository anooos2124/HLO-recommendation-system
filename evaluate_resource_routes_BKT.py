"""Evaluate the three HLO routes on the repository's development recommendation cases."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from hlo_recommender.agent import HLORecommenderAgent
from hlo_recommender.evaluation import mean, ranking_metrics
from hlo_recommender.io import read_jsonl, write_json, write_jsonl
from hlo_recommender.knowledge import HLO, template_query
from hlo_recommender.models.bkt import ordered
from hlo_recommender.recommendation import rank

from run_colab_study import ARMS, inspect_predictions


def evaluate(run, base):
    agent = HLORecommenderAgent.from_config(
        "configs/default.toml", "artifacts/bkt/development-001/model.json"
    )
    runtime = agent.runtime
    cases = read_jsonl("data/development/questions.test.jsonl")
    labels = {}
    expected = {}
    benchmark = []
    for row in cases:
        skills = agent.grounding_tool.execute(row["question"]).data
        if len(skills) != 1:
            raise ValueError("Expected one skill in each resource case.")
        term = skills[0]["label"]
        label = next(name for name, uri in runtime.grounder.aliases.items() if uri == str(HLO[term]))
        labels[row["id"]] = term
        expected[term] = {str(item[0]) for item in runtime.knowledge.schema.query(
            f"SELECT DISTINCT ?parent WHERE {{ <{HLO[term]}> <http://www.w3.org/2000/01/rdf-schema#subClassOf> ?parent . FILTER(isIRI(?parent)) }}"
        )}
        if not expected[term]:
            raise ValueError(f"Missing named parents for {term}.")
        benchmark.append({**row, "question": f"What are the named direct parent classes of {label}? [HLO:{term}]"})

    evaluation = run / "resource_development"
    evaluation.mkdir(exist_ok=False)
    events = ordered(read_jsonl("data/development/assessments.test.jsonl"))
    learners = sorted({row["learner_id"] for row in events})
    histories = {}
    for i, row in enumerate(cases):
        learner = learners[i % len(learners)]
        skill = str(HLO[labels[row["id"]]])
        attempts = [event for event in events if event["learner_id"] == learner and event["skill_id"] == skill][:4]
        if len(attempts) != 4:
            raise ValueError("A complete four-attempt history is required for the integration check.")
        mastery = agent.params.initial
        for event in attempts:
            mastery = agent.params.update(mastery, event["correct"])
        histories[row["id"]] = (skill, mastery, [event["event_id"] for event in attempts])
    comparison = {}
    for arm in ARMS:
        predictions = None
        if arm != "agent_template":
            adapter = run / arm / "best_adapter"
            tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
            network = AutoModelForSeq2SeqLM.from_pretrained(base, local_files_only=True)
            model = PeftModel.from_pretrained(network, adapter).cuda().eval()
            predictions = {
                row["id"]: row for row in inspect_predictions(
                    model, tokenizer, benchmark, runtime.knowledge, expected, {}, arm, 16
                )
            }
            del model, network
        records = []
        live_records = []
        for row in cases:
            started = perf_counter()
            term = labels[row["id"]]
            context = row["context"]
            skills = [str(HLO[term])]
            mastery = row["learner_state"]
            agent.bkt_tool.execute("development_case", skills, state=mastery)
            parent_record = predictions[row["id"]] if predictions else None
            allowed = parent_record is None or (
                parent_record["valid"] and f"h:{term} r:subClassOf" in (parent_record["query"] or "")
            )
            ids = []
            live_ids = []
            raw_query = None
            skill, history_mastery, evidence_ids = histories[row["id"]]
            if allowed:
                query = template_query(skills, context["level"], context["minutes"])
                retrieval = runtime.select([query])
                if retrieval["status"] != "executed":
                    raise RuntimeError("The shared resource query did not execute.")
                raw_query = retrieval["query"]
                ranked = rank(
                    [runtime.by_id[iri] for iri in retrieval["resource_ids"]],
                    context, skills, mastery, runtime.config["weights"], top_k=5,
                    initial_mastery=agent.params.initial,
                )
                ids = [item["resource_id"] for item in ranked["ranked"]]
                live_ranked = rank(
                    [runtime.by_id[iri] for iri in retrieval["resource_ids"]],
                    context, skills, {skill: history_mastery}, runtime.config["weights"],
                    top_k=5, initial_mastery=agent.params.initial,
                )
                live_ids = [item["resource_id"] for item in live_ranked["ranked"]]
            live_records.append({
                "id": row["id"], "ontology_gate": allowed, "assessment_ids": evidence_ids,
                "BKT_mastery": history_mastery, "ranked_ids": live_ids,
                "scope": "integration trace; no relevance grades were assigned to these matched histories",
            })
            records.append({
                "id": row["id"], "family_id": row["family_id"],
                "ontology_gate": allowed, "concept_query": parent_record["query"] if parent_record else None,
                "resource_query": raw_query, "ranked_ids": ids,
                "ranking_ms": 1000 * (perf_counter() - started),
                **ranking_metrics(ids, row["relevance"], k=5),
            })
        write_jsonl(evaluation / f"{arm}.jsonl", records)
        write_jsonl(evaluation / f"{arm}_BKT_history.jsonl", live_records)
        comparison[arm] = {key: mean(row[key] for row in records) for key in (
            "ontology_gate", "top1", "hit3", "map_at_k", "ndcg_at_k"
        )}
    write_json(evaluation / "metrics.json", {
        "n_per_arm": len(cases), "families": len({row["family_id"] for row in cases}),
        "source": "synthetic development resource requests with scripted mastery snapshots and rule-generated relevance grades",
        "scope": "paired integration check with shared deterministic resource query and ranking",
        "comparison": comparison,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=Path("artifacts/base/mt5-small"))
    args = cli.parse_args()
    run = json.loads((args.run / "run.json").read_text())
    if run["status"] != "completed":
        raise SystemExit("Complete both neural fits before running the resource route check.")
    evaluate(args.run, args.base)
