"""CLI entry point for the research agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.config import get_settings
from agent.runner import ResearchRun, run_research
from agent.tools import ingest_docs

console = Console()


_VALID_TOOLS = {"web_search", "rag_search"}
_VALID_FAILURE_MODES = {"timeout", "malformed", "error"}


def _parse_failures(items: list[str] | None) -> dict[str, str]:
    failures: dict[str, str] = {}
    for item in items or []:
        if ":" not in item:
            raise ValueError(f"Invalid --simulate-failure '{item}'. Use tool:mode (e.g., web_search:timeout).")
        tool, mode = (part.strip() for part in item.split(":", 1))
        if tool not in _VALID_TOOLS:
            raise ValueError(f"Unknown tool '{tool}' in --simulate-failure. Choose from: {', '.join(sorted(_VALID_TOOLS))}.")
        if mode not in _VALID_FAILURE_MODES:
            raise ValueError(f"Unknown failure mode '{mode}'. Choose from: {', '.join(sorted(_VALID_FAILURE_MODES))}.")
        failures[tool] = mode
    return failures


def render_run(run: ResearchRun) -> None:
    console.print(Panel(f"[bold]Question:[/bold] {run.final_answer.question}", title="Research Agent"))

    plan_table = Table(title="1. Research Plan", show_lines=True)
    plan_table.add_column("Step", style="cyan", width=6)
    plan_table.add_column("Tool", style="magenta", width=12)
    plan_table.add_column("Goal")
    plan_table.add_column("Query", style="green")
    for step in run.plan.steps:
        plan_table.add_row(str(step.id), step.tool, step.goal, step.query)
    console.print(plan_table)

    exec_table = Table(title="2. Tool Execution", show_lines=True)
    exec_table.add_column("Step", width=6)
    exec_table.add_column("Tool", width=12)
    exec_table.add_column("Status", width=10)
    exec_table.add_column("Attempts", width=9)
    exec_table.add_column("Latency", width=10)
    exec_table.add_column("Details")
    for res in run.step_results:
        status_style = {
            "success": "[green]success[/green]",
            "empty": "[yellow]empty[/yellow]",
            "failed": "[red]failed[/red]",
        }[res.status]
        detail = f"{len(res.sources)} source(s)" if res.error is None else res.error
        exec_table.add_row(
            str(res.step_id),
            res.tool,
            status_style,
            str(res.attempts),
            f"{res.latency_ms:.0f} ms",
            detail,
        )
    console.print(exec_table)

    fs = run.filter_stats
    console.print(
        f"[bold]3. Source Filtering:[/bold] kept {fs.kept_count}/{fs.raw_count} "
        f"(low_score={fs.removed_low_score}, duplicates={fs.removed_duplicates}, "
        f"noisy={fs.removed_noisy}, sanitized_injections={fs.sanitized_injections})\n"
    )

    ans = run.final_answer
    conf_color = {"high": "green", "medium": "yellow", "low": "red"}[ans.confidence]
    console.print(
        Panel(
            ans.short_answer,
            title=f"4. Short Answer (Confidence: [{conf_color}]{ans.confidence.upper()}[/{conf_color}])",
        )
    )

    console.print("[bold]Key Findings:[/bold]")
    for finding in ans.key_findings:
        console.print(f"  - {finding}")

    console.print("\n[bold]Sources Used:[/bold]")
    if not ans.sources:
        console.print("  (none)")
    else:
        for idx, src in enumerate(ans.sources, start=1):
            console.print(f"  [{idx}] {src.title} ({src.tool}, score={src.score:.2f}) -> {src.url}")

    console.print("\n[bold]Limitations & Assumptions:[/bold]")
    for lim in ans.limitations:
        console.print(f"  - {lim}")

    console.print("\n[bold]Suggested Next Steps:[/bold]")
    for nxt in ans.next_steps:
        console.print(f"  - {nxt}")

    console.print(f"\n[dim]Total latency: {run.total_latency_ms:.0f} ms | Trace: {run.trace_path}[/dim]")


def main() -> int:
    parser = argparse.ArgumentParser(description="Research Agent CLI")
    parser.add_argument("-q", "--query", type=str, help="Research question to answer")
    parser.add_argument("--json-out", type=Path, help="Optional path to write FinalAnswer JSON")
    parser.add_argument(
        "--simulate-failure",
        action="append",
        help="Simulate tool failure for testing/demo (format: tool:mode, e.g. web_search:timeout)",
    )
    parser.add_argument("--reindex", action="store_true", help="Force re-indexing of data/docs into ChromaDB")
    args = parser.parse_args()

    cfg = get_settings()
    if args.reindex:
        count = ingest_docs(settings=cfg, force_reindex=True)
        console.print(f"[green]Re-indexed {count} chunks from {cfg.docs_dir}[/green]")
        if not args.query:
            return 0

    question = args.query
    if not question:
        try:
            question = console.input("[bold cyan]Enter your research question:[/bold cyan] ").strip()
        except EOFError:
            return 1

    if not question:
        console.print("[red]Error: Please provide a non-empty research question.[/red]")
        return 1

    try:
        failures = _parse_failures(args.simulate_failure)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    run = run_research(question, settings=cfg, simulate_failures=failures or None)
    render_run(run)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(run.final_answer.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(f"[green]Saved structured output to {args.json_out}[/green]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
