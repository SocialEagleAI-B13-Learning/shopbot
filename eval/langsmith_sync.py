"""LangSmith: the evaluation set as a dataset, and each eval run as an experiment.

    python eval/langsmith_sync.py --upload            # create / update the "ShopBot Eval" dataset
    python scripts/run_eval.py --langsmith            # run, then log the run as an experiment

In smith.langchain.com → Datasets & Experiments → "ShopBot Eval" you then see every run side by side
(CrewAI vs LangGraph, GPT-5.6 vs Hermes, before vs after a prompt change), with one score per check
(agent, tools, safety, grounding, language, store effects) on every example.

Customer messages are synthetic, and the same PII masking as the live traces applies before upload.
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.tracing import mask_pii  # noqa: E402

DATASET_NAME = "ShopBot Eval"
DESCRIPTION = ("ShopBot (CartWise AI) evaluation set: customer conversations in English, Tamil, Hindi, Tanglish "
               "and Hinglish - shopping, orders, FAQ, handoff, safety, grounding - with the expected behaviour.")


def get_client() -> Any:
    import os

    from agents.tracing import client
    if not os.getenv("LANGSMITH_API_KEY", "").strip():
        raise RuntimeError("LangSmith is not configured: set LANGSMITH_API_KEY in .env")
    return client()                                   # the PII-masking client used for live traces


def example_for(case: dict) -> dict:
    return {"inputs": mask_pii({"turns": case["turns"], "language": case["language"]}),
            "outputs": {"expect": case["expect"]},
            "metadata": {"case_id": case["id"], "category": case["category"], "language": case["language"],
                         "tags": case.get("tags", []), "note": case.get("note", "")}}


def upload_dataset(cases: list[dict], client: Any = None, name: str = DATASET_NAME) -> dict:
    """Create the dataset if needed and add the cases it doesn't have yet (matched by case_id). Returns
    {"dataset_id", "added", "total", "ids": {case_id: example_id}}."""
    client = client or get_client()
    if client.has_dataset(dataset_name=name):
        ds = client.read_dataset(dataset_name=name)
    else:
        ds = client.create_dataset(name, description=DESCRIPTION)
    existing = {(ex.metadata or {}).get("case_id"): str(ex.id) for ex in client.list_examples(dataset_id=ds.id)}
    new = [c for c in cases if c["id"] not in existing]
    for i in range(0, len(new), 100):
        client.create_examples(dataset_id=ds.id, examples=[example_for(c) for c in new[i:i + 100]])
    if new:
        existing = {(ex.metadata or {}).get("case_id"): str(ex.id) for ex in client.list_examples(dataset_id=ds.id)}
    return {"dataset_id": str(ds.id), "added": len(new), "total": len(existing), "ids": existing}


def log_experiment(result: dict, cases: list[dict], client: Any = None, name: str = DATASET_NAME) -> dict:
    """One experiment per eval run: a run per case linked to its dataset example, plus a 0/1 score per check."""
    client = client or get_client()
    ds = upload_dataset(cases, client, name)
    run = result["run"]
    experiment = f"shopbot-{run['mode']}-{run['framework']}-{run['id']}"
    client.create_project(experiment, reference_dataset_id=ds["dataset_id"],
                          metadata={"mode": run["mode"], "framework": run["framework"], "models": run["models"],
                                    "pass_rate": result["summary"]["overall"]["pass_rate"]},
                          description=f"ShopBot eval {run['id']}")
    start = datetime.fromisoformat(run["started"])
    logged = 0
    for c in result["cases"]:
        example_id = ds["ids"].get(c["id"])
        if not example_id:
            continue
        run_id = uuid.uuid4()
        t0 = start + timedelta(milliseconds=logged)
        client.create_run(name="ShopBot", run_type="chain", id=run_id, project_name=experiment,
                          inputs=mask_pii({"turns": [t["user"] for t in c["turns"]]}),
                          outputs=mask_pii({"replies": [t["reply"] for t in c["turns"]],
                                            "agent": c["turns"][-1]["agent"] if c["turns"] else "",
                                            "tools": sorted({x for t in c["turns"] for x in t["tools"]})}),
                          reference_example_id=example_id, start_time=t0,
                          end_time=t0 + timedelta(milliseconds=c["latency_ms"]), error=c.get("error"),
                          extra={"metadata": {"case_id": c["id"], "category": c["category"],
                                              "language": c["language"]}})
        client.create_feedback(run_id, key="passed", score=1.0 if c["passed"] else 0.0)
        per_check: dict[str, list[bool]] = {}
        for ch in c["checks"]:
            per_check.setdefault(ch["name"].split(":")[-1], []).append(ch["passed"])
        for key, oks in per_check.items():
            client.create_feedback(run_id, key=key, score=1.0 if all(oks) else 0.0)
        logged += 1
    return {"experiment": experiment, "dataset": name, "runs": logged, "dataset_examples": ds["total"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="create / update the dataset in LangSmith")
    args = ap.parse_args()
    if not args.upload:
        ap.print_help()
        return 1
    from dotenv import load_dotenv
    load_dotenv(override=True)
    from eval.runner import load_cases
    info = upload_dataset(load_cases())
    print(f"LangSmith dataset '{DATASET_NAME}': {info['total']} examples ({info['added']} new)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
