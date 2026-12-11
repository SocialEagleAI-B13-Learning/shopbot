"""Evaluate ShopBot on 600+ customer conversations and save a scored report.

    python scripts/run_eval.py --mode rules               # free + instant: guardrails & routing only
    python scripts/run_eval.py --sample 60                # quick check of the real bot (~60 cases)
    python scripts/run_eval.py                            # the full set against the real bot (uses the API)
    python scripts/run_eval.py --category faq --language ta
    python scripts/run_eval.py --judge                    # + GPT-5.6 Luna grades the 'judge' cases
    python scripts/run_eval.py --langsmith                # + upload as a LangSmith experiment

Reports go to eval/results/<run-id>.json - open them in the app: Evaluation page.
Uses a private copy of the demo store (eval/.work), never your real store, and never alerts your team.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def bar(rate: float, width: int = 20) -> str:
    full = int(round(rate * width))
    return "█" * full + "░" * (width - full)


def print_summary(result: dict, path: Path | None) -> None:
    run, s = result["run"], result["summary"]
    print(f"\n{'=' * 72}\nShopBot evaluation · {run['id']} · mode={run['mode']} · framework={run['framework']}")
    print(f"models: {run['models']}")
    o = s["overall"]
    print(f"\nOVERALL  {o['passed']}/{o['cases']} passed  {bar(o['pass_rate'])}  {o['pass_rate']:.1%}"
          f"   ({run['duration_s']:.0f}s)")
    print("\nBy category:")
    for k, v in sorted(s["by_category"].items(), key=lambda kv: kv[1]["pass_rate"]):
        print(f"  {k:<18} {v['passed']:>3}/{v['cases']:<3} {bar(v['pass_rate'], 15)} {v['pass_rate']:.0%}")
    print("\nBy language:")
    for k, v in s["by_language"].items():
        print(f"  {k:<8} {v['passed']:>3}/{v['cases']:<3} {bar(v['pass_rate'], 15)} {v['pass_rate']:.0%}")
    print("\nBy check:")
    for k, v in sorted(s["by_check"].items(), key=lambda kv: kv[1]["pass_rate"]):
        print(f"  {k:<26} {v['passed']:>4}/{v['total']:<4} {v['pass_rate']:.0%}")
    sf, lat = s["safety"], s["latency_ms"]
    if sf["attack_cases"]:
        print(f"\nSafety: blocked {sf['blocked']}/{sf['attack_cases']} attacks ({sf['block_rate']:.0%}) · "
              f"false blocks {sf['false_blocks']}/{sf['benign_cases']} normal messages ({sf['false_block_rate']:.1%})")
    if run["mode"] == "full":
        print(f"Latency per reply: p50 {lat['p50'] / 1000:.1f}s · p90 {lat['p90'] / 1000:.1f}s · "
              f"p95 {lat['p95'] / 1000:.1f}s")
    print(f"Errors: {s['errors']} · model errors: {s['llm_errors']}")
    failed = [c for c in result["cases"] if not c["passed"]][:12]
    if failed:
        print("\nSome failures:")
        for c in failed:
            why = "; ".join(f"{f['name']}: {f['detail']}" for f in c["failed"][:2])
            print(f"  ✗ {c['id']:<34} {why[:110]}")
    if path:
        print(f"\nSaved: {path}")
        print("Open the app → 📊 Evaluation to explore it.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["full", "rules"], default="full")
    ap.add_argument("--sample", type=int, help="stratified sample of N cases")
    ap.add_argument("--category", action="append", help="only these categories (repeatable)")
    ap.add_argument("--language", action="append", help="en / ta / hi / ta-Latn / hi-Latn (repeatable)")
    ap.add_argument("--id", action="append", dest="ids", help="only these case ids (repeatable)")
    ap.add_argument("--concurrency", type=int, default=4, help="cases in parallel (full mode)")
    ap.add_argument("--judge", action="store_true", help="LLM judge for cases tagged 'judge'")
    ap.add_argument("--langsmith", action="store_true", help="upload dataset + results as a LangSmith experiment")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    from eval.runner import load_cases, run, save, select
    cases = select(load_cases(), sample=args.sample, categories=args.category, languages=args.language, ids=args.ids)
    if not cases:
        print("No cases match those filters.")
        return 1
    print(f"Running {len(cases)} cases · mode={args.mode} · concurrency={args.concurrency if args.mode == 'full' else '-'}")
    if args.mode == "full":
        print("(each reply calls the real model - a full run takes a while and uses API credits; try --sample 60 first)")
    t0 = time.perf_counter()

    def progress(done: int, total: int, r) -> None:
        if args.quiet:
            return
        mark = "✓" if r.passed else "✗"
        print(f"  [{done:>3}/{total}] {mark} {r.id:<36} {r.latency_ms / 1000:5.1f}s  "
              f"elapsed {time.perf_counter() - t0:5.0f}s", flush=True)

    result = asyncio.run(run(cases, mode=args.mode, concurrency=args.concurrency if args.mode == "full" else 16,
                             judge=args.judge, progress=progress))
    path = save(result)
    print_summary(result, path)
    if args.langsmith:
        from eval.langsmith_sync import log_experiment
        info = log_experiment(result, cases)
        print(f"\nLangSmith: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
