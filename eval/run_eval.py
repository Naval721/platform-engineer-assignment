"""Runs the 6-query evaluation suite and writes sample JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.runner import run_research

console = Console()


def evaluate_all(queries_path: Path, out_dir: Path) -> dict:
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = PROJECT_ROOT / "eval" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    table = Table(title="Research Agent Evaluation Results", show_lines=True)
    table.add_column("ID", style="cyan")
    table.add_column("Tools Used")
    table.add_column("Kept/Raw")
    table.add_column("Confidence")
    table.add_column("Citations")
    table.add_column("Latency")
    table.add_column("Pass")

    passed_count = 0
    for item in queries:
        qid = item["id"]
        question = item["question"]
        sim_fail = item.get("simulate_failures")
        run = run_research(question, simulate_failures=sim_fail)
        ans = run.final_answer

        tools_used = sorted({s.tool for s in run.plan.steps})
        expected_tools = item.get("expected_tools", [])
        has_citations = any("[" in f and "]" in f for f in ans.key_findings)
        is_total_failure_case = sim_fail and set(sim_fail.keys()) >= {"web_search", "rag_search"}
        is_partial_failure_case = bool(sim_fail) and not is_total_failure_case

        checks = {
            "valid_schema": bool(ans.short_answer and ans.key_findings and ans.limitations and ans.next_steps),
            "expected_tools_used": all(t in tools_used for t in expected_tools),
            "expected_behavior_met": (
                (ans.confidence == "low" and len(ans.sources) == 0)
                if is_total_failure_case
                else (len(ans.sources) > 0 and has_citations)
            ),
            "failure_guardrail_ok": (
                (ans.confidence != "high") if (is_partial_failure_case or is_total_failure_case) else True
            ),
            "failure_disclosed": (
                any("fail" in lim.lower() or "timeout" in lim.lower() or "error" in lim.lower() for lim in ans.limitations)
                if sim_fail
                else True
            ),
        }
        passed = all(checks.values())
        if passed:
            passed_count += 1

        sample_file = samples_dir / f"{qid}.json"
        sample_file.write_text(
            json.dumps(
                {
                    "id": qid,
                    "plan": run.plan.model_dump(),
                    "step_results": [r.model_dump() for r in run.step_results],
                    "filter_stats": run.filter_stats.model_dump(),
                    "final_answer": ans.model_dump(),
                    "checks": checks,
                    "total_latency_ms": run.total_latency_ms,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        records.append(
            {
                "id": qid,
                "question": question,
                "tools_used": tools_used,
                "raw_sources": run.filter_stats.raw_count,
                "kept_sources": run.filter_stats.kept_count,
                "confidence": ans.confidence,
                "has_citations": has_citations,
                "total_latency_ms": run.total_latency_ms,
                "checks": checks,
                "passed": passed,
                "trace_path": run.trace_path,
            }
        )

        table.add_row(
            qid,
            ", ".join(tools_used),
            f"{run.filter_stats.kept_count}/{run.filter_stats.raw_count}",
            ans.confidence,
            "yes" if has_citations else "no",
            f"{run.total_latency_ms:.0f} ms",
            "[green]PASS[/green]" if passed else "[red]FAIL[/red]",
        )

    console.print(table)
    console.print(f"\nPassed {passed_count}/{len(queries)} evaluation cases.")

    summary = {
        "total": len(queries),
        "passed": passed_count,
        "results": records,
    }
    (out_dir / "latest_eval.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    evaluate_all(PROJECT_ROOT / "eval" / "queries.json", PROJECT_ROOT / "eval" / "results")
