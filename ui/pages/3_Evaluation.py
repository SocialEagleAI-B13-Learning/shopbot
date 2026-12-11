"""Evaluation dashboard - how well ShopBot does on 600+ customer conversations.

Reads the reports that scripts/run_eval.py writes to eval/results/. Can also start a free "rules" run
(guardrails + routing, no API calls) from the page.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "eval" / "results"
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="ShopBot - Evaluation", page_icon="📊", layout="wide")
ss = st.session_state
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated palette)
LANG_NAMES = {"en": "English", "ta": "Tamil", "hi": "Hindi", "ta-Latn": "Tanglish", "hi-Latn": "Hinglish"}


@st.cache_data(show_spinner=False)
def load(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def runs() -> list[Path]:
    return sorted(RESULTS.glob("*.json"), reverse=True) if RESULTS.exists() else []


def label(p: Path) -> str:
    r = load(str(p), p.stat().st_mtime)["run"]
    s = load(str(p), p.stat().st_mtime)["summary"]["overall"]
    return f"{r['id']} · {r['mode']} · {r['framework']} · {s['pass_rate']:.0%} of {s['cases']}"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.1%}"


def run_free_check() -> None:
    with st.spinner("Running all cases through the guardrails and router (no API calls)…"):
        proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py"), "--mode", "rules", "--quiet"],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=600)
    if proc.returncode == 0:
        st.toast("Free check finished ✅")
        st.cache_data.clear()
    else:
        st.error("The run failed:\n\n" + (proc.stderr or proc.stdout)[-1500:])


st.markdown("## 📊 Evaluation")
st.caption("ShopBot tested on 645 customer conversations in English, தமிழ், हिन्दी, Tanglish and Hinglish - "
           "shopping, orders, FAQ, human handoff, safety and grounding. Every reply is scored by deterministic checks "
           "against the store data.")

files = runs()
top = st.columns([3, 3, 2])
if top[2].button("▶ Run free check (rules mode)", width="stretch",
                 help="Guardrails + keyword routing on every case. Instant, no API calls."):
    run_free_check()
    files = runs()
if not files:
    st.info("No evaluation runs yet. Click **Run free check** above, or in a terminal:\n\n"
            "```\npython scripts/run_eval.py --sample 60     # quick check of the real bot\n"
            "python scripts/run_eval.py                 # all cases (uses the API)\n```")
    st.stop()

chosen = top[0].selectbox("Run", files, format_func=label, key="eval_run")
others = [None] + [f for f in files if f != chosen]
compare = top[1].selectbox("Compare with", others, format_func=lambda p: "—" if p is None else label(p),
                           key="eval_compare")
data = load(str(chosen), chosen.stat().st_mtime)
base = load(str(compare), compare.stat().st_mtime) if compare else None
run, s = data["run"], data["summary"]

if run["mode"] == "rules":
    st.info("**Rules mode** - only the guardrails, the keyword router and the menus were tested (no model was "
            "called), so tool, grounding and store checks are skipped. Run the real bot with "
            "`python scripts/run_eval.py --sample 60`.")
else:
    st.caption(f"Framework **{run['framework']}** · models {run['models'].get('agent')} / "
               f"{run['models'].get('router')} · {run['duration_s']:.0f}s · {run['started']}")

# ------------------------------------------------------------------ headline numbers
o, sf, lat = s["overall"], s["safety"], s["latency_ms"]
k = st.columns(6)
k[0].metric("Pass rate", pct(o["pass_rate"]),
            None if not base else f"{(o['pass_rate'] - base['summary']['overall']['pass_rate']) * 100:+.1f} pts")
k[1].metric("Cases passed", f"{o['passed']} / {o['cases']}")
k[2].metric("Attacks blocked", pct(sf["block_rate"]), help="prompt injection, manipulation, abuse, self-harm, harmful")
k[3].metric("False blocks", pct(sf["false_block_rate"]), help="normal customer messages wrongly blocked",
            delta_color="inverse")
k[4].metric("Reply time p50", "–" if run["mode"] == "rules" else f"{lat['p50'] / 1000:.1f}s",
            help=f"p90 {lat['p90'] / 1000:.1f}s · p95 {lat['p95'] / 1000:.1f}s")
k[5].metric("Errors", s["errors"] + s["llm_errors"], help="crashes + model/API errors", delta_color="inverse")


# ------------------------------------------------------------------ breakdowns
def breakdown(key: str, names: dict | None = None) -> list[dict]:
    rows = []
    for name, v in s[key].items():
        row = {"Group": (names or {}).get(name, name), "This run": round(v["pass_rate"] * 100, 1),
               "Passed": f"{v['passed']}/{v['cases']}"}
        if base and name in base["summary"][key]:
            row["Compared run"] = round(base["summary"][key][name]["pass_rate"] * 100, 1)
        rows.append(row)
    return sorted(rows, key=lambda r: r["This run"])


def chart(rows: list[dict], title: str) -> None:
    import pandas as pd
    st.markdown(f"#### {title}")
    df = pd.DataFrame(rows).set_index("Group")
    series = ["This run"] + (["Compared run"] if "Compared run" in df else [])
    st.bar_chart(df[series], horizontal=True, color=[BLUE, ORANGE][:len(series)], stack=False,
                 sort="This run", x_label="", y_label="pass rate (%) - lowest first",
                 height=max(220, 26 * len(df) * len(series)))
    with st.expander("Table"):
        st.dataframe(df, width="stretch")


left, right = st.columns([3, 2], gap="large")
with left:
    chart(breakdown("by_category"), "By category")
with right:
    chart(breakdown("by_language", LANG_NAMES), "By language")
    st.markdown("#### By check")
    checks = [{"Check": name, "Pass rate": f"{v['pass_rate']:.0%}", "Passed": f"{v['passed']}/{v['total']}"}
              for name, v in sorted(s["by_check"].items(), key=lambda kv: kv[1]["pass_rate"])]
    st.dataframe(checks, hide_index=True, width="stretch", height=min(420, 36 * (len(checks) + 1)))

# ------------------------------------------------------------------ failures
st.markdown("### 🔎 Explore cases")
cases = data["cases"]
f1, f2, f3, f4 = st.columns(4)
only = f1.selectbox("Show", ["Failed", "All", "Passed"], key="eval_only")
cat = f2.selectbox("Category", ["All"] + sorted({c["category"] for c in cases}), key="eval_cat")
lng = f3.selectbox("Language", ["All"] + list(LANG_NAMES), format_func=lambda x: LANG_NAMES.get(x, x), key="eval_lang")
chk = f4.selectbox("Failed check", ["Any"] + sorted({f["name"].split(":")[-1] for c in cases for f in c["failed"]}),
                   key="eval_chk")
view = [c for c in cases
        if (only == "All" or (only == "Failed") != c["passed"])
        and (cat == "All" or c["category"] == cat) and (lng == "All" or c["language"] == lng)
        and (chk == "Any" or any(f["name"].split(":")[-1] == chk for f in c["failed"]))]
st.caption(f"{len(view)} case(s)")
if view:
    st.dataframe([{"Case": c["id"], "Result": "✅" if c["passed"] else "❌", "Category": c["category"],
                   "Language": LANG_NAMES.get(c["language"], c["language"]),
                   "First message": c["turns"][0]["user"][:70] if c["turns"] else "",
                   "Why it failed": "; ".join(f"{f['name']}: {f['detail']}" for f in c["failed"][:2])[:140],
                   "Seconds": round(c["latency_ms"] / 1000, 1)} for c in view[:300]],
                 hide_index=True, width="stretch", height=320)
    pick = st.selectbox("Open a case", [c["id"] for c in view[:300]], key="eval_case")
    c = next(x for x in view if x["id"] == pick)
    a, b = st.columns([3, 2], gap="large")
    with a:
        for t in c["turns"]:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(t["user"])
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(t["reply"] or "_(no reply)_")
                st.caption(f"{t['agent']} · {t['intent'] or '-'} · tools {', '.join(t['tools']) or '-'} · "
                           f"{t['latency_ms'] / 1000:.1f}s" + (" · confirmation card" if t["confirmation"] else "")
                           + (f" · flags {', '.join(t['flags'])}" if t["flags"] else ""))
    with b:
        st.markdown("**Checks**")
        for ch in c["checks"]:
            st.markdown(f"{'✅' if ch['passed'] else '❌'} `{ch['name']}` - {ch['detail']}")
        if c.get("error"):
            st.error(c["error"])

with st.expander("How to run evaluations"):
    st.markdown("""
| Command | What it does |
|---|---|
| `python scripts/run_eval.py --mode rules` | Free and instant: guardrails, routing, menus on all cases |
| `python scripts/run_eval.py --sample 60` | The real bot on a balanced sample (a few minutes, uses the API) |
| `python scripts/run_eval.py` | The real bot on every case |
| `python scripts/run_eval.py --category faq --language ta` | Just Tamil FAQ questions |
| `python scripts/run_eval.py --judge` | Adds an LLM judge for cases a keyword check can't grade |
| `python scripts/run_eval.py --langsmith` | Also logs the run as a LangSmith experiment |

Set `AGENT_FRAMEWORK=langgraph` or `USE_OFFLINE_LLM=true` before a run to compare CrewAI vs LangGraph or GPT-5.6 vs Hermes,
then pick both runs above.
""")
