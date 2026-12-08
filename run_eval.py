"""Run every dataset task on the selected models and report the comparison.

The console shows one Rich table: accuracy, latency, price, and quality per
dollar. A per-call log is written to ``results/latest_run.json``. One failed
model or task is recorded and the rest of the run continues.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict
from rich.console import Console
from rich.table import Table

from evaluators import Score, evaluate
from providers import BaseProvider, ProviderResult, build_provider

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS = (
    "gpt-4o-mini",
    "gpt-4o",
    "claude-3-5-haiku",
    "claude-3-5-sonnet",
)
ProviderFactory = Callable[[str], BaseProvider]


class Task(BaseModel):
    """One benchmark item loaded from ``dataset.json``."""

    model_config = ConfigDict(frozen=True)

    id: str
    category: str
    eval_type: str
    prompt: str
    expected_output: object


class TaskRun(BaseModel):
    """One model answer and the score assigned to it."""

    model_config = ConfigDict(frozen=True)

    model: str
    task_id: str
    category: str
    eval_type: str
    evaluator: str
    score: float
    latency_sec: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    judge_cost_usd: float
    ok: bool
    error: str | None
    detail: str
    response: str


class ModelSummary(BaseModel):
    """Aggregates shown in the console table for one model."""

    model_config = ConfigDict(frozen=True)

    model: str
    accuracy_pct: float
    avg_latency_sec: float
    total_cost_usd: float
    quality_per_usd: float | None
    judge_cost_usd: float


class BenchmarkReport(BaseModel):
    """Full run: summaries for the table and one record per task."""

    model_config = ConfigDict(frozen=True)

    started_at: str
    finished_at: str
    judge_model: str
    dataset: str
    summaries: list[ModelSummary]
    runs: list[TaskRun]


def load_tasks(path: Path) -> list[Task]:
    """Load the task list from a JSON array."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must be a JSON array of tasks")
    return [Task.model_validate(item) for item in raw]


def selected_models(raw: str | None) -> list[str]:
    """Read model ids from ``--models`` or ``BENCHMARK_MODELS``."""
    load_dotenv()
    source = raw if raw is not None else os.environ.get("BENCHMARK_MODELS", "")
    models = [item.strip() for item in source.split(",") if item.strip()]
    if models:
        return models
    return list(DEFAULT_MODELS)


def selected_judge(raw: str | None) -> str:
    """Read the judge model id from ``--judge`` or ``JUDGE_MODEL``."""
    load_dotenv()
    if raw is not None and raw.strip():
        return raw.strip()
    configured = os.environ.get("JUDGE_MODEL", "").strip()
    return configured or "gpt-4o-mini"


def run_benchmark(
    tasks: list[Task],
    models: list[str],
    *,
    judge: BaseProvider | None,
    judge_model: str,
    dataset: str,
    provider_factory: ProviderFactory = build_provider,
    on_task: Callable[[TaskRun], None] | None = None,
) -> BenchmarkReport:
    """Evaluate every task on every model. Failures stay inside the report."""
    started_at = _now()
    runs: list[TaskRun] = []
    for model in models:
        try:
            provider = provider_factory(model)
        except Exception as exc:
            for task in tasks:
                record = _failed_task(model, task, f"{type(exc).__name__}: {exc}")
                runs.append(record)
                if on_task is not None:
                    on_task(record)
            continue
        for task in tasks:
            record = _run_task(provider, task, judge)
            runs.append(record)
            if on_task is not None:
                on_task(record)
    return BenchmarkReport(
        started_at=started_at,
        finished_at=_now(),
        judge_model=judge_model,
        dataset=dataset,
        summaries=summarize(models, runs),
        runs=runs,
    )


def summarize(models: list[str], runs: list[TaskRun]) -> list[ModelSummary]:
    """Average accuracy and latency, sum price, and divide quality by price."""
    summaries: list[ModelSummary] = []
    for model in models:
        group = [item for item in runs if item.model == model]
        count = len(group)
        if count == 0:
            summaries.append(
                ModelSummary(
                    model=model,
                    accuracy_pct=0.0,
                    avg_latency_sec=0.0,
                    total_cost_usd=0.0,
                    quality_per_usd=None,
                    judge_cost_usd=0.0,
                )
            )
            continue
        mean_score = sum(item.score for item in group) / count
        total_cost = sum(item.cost_usd for item in group)
        summaries.append(
            ModelSummary(
                model=model,
                accuracy_pct=mean_score * 100.0,
                avg_latency_sec=sum(item.latency_sec for item in group) / count,
                total_cost_usd=total_cost,
                quality_per_usd=None if total_cost <= 0 else mean_score / total_cost,
                judge_cost_usd=sum(item.judge_cost_usd for item in group),
            )
        )
    return summaries


def render_table(report: BenchmarkReport, console: Console | None = None) -> None:
    """Print the comparison table. Quality/Price is mean score divided by USD."""
    out = console or Console()
    table = Table(title="Сравнение моделей", padding=(0, 1))
    table.add_column("Модель", style="bold")
    table.add_column("Средняя точность %", justify="right")
    table.add_column("Средняя задержка сек", justify="right")
    table.add_column("Итоговая цена $", justify="right")
    table.add_column("Соотношение Quality/Price", justify="right")
    for row in report.summaries:
        ratio = "n/a" if row.quality_per_usd is None else f"{row.quality_per_usd:.2f}"
        table.add_row(
            row.model,
            f"{row.accuracy_pct:.1f}",
            f"{row.avg_latency_sec:.3f}",
            f"{row.total_cost_usd:.6f}",
            ratio,
        )
    out.print(table)
    out.print(
        "Quality/Price = средняя точность (0–1) / цена ответов модели ($). "
        f"Судья: {report.judge_model}. Его стоимость записана в лог отдельно."
    )


def save_report(path: Path, report: BenchmarkReport) -> None:
    """Write the detailed run log as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_judge(model: str, factory: ProviderFactory = build_provider) -> BaseProvider | None:
    """Construct the judge. Return None when that client cannot be created."""
    try:
        return factory(model)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run the benchmark, print the table, and save the log."""
    _configure_stdout()
    args = _parser().parse_args(argv)
    console = Console()
    try:
        tasks = load_tasks(args.dataset)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]Не удалось прочитать датасет:[/red] {exc}")
        return 1
    models = selected_models(args.models)
    judge_model = selected_judge(args.judge)
    judge = build_judge(judge_model)
    if judge is None:
        console.print(
            f"[yellow]Судья {judge_model} недоступен. "
            "Задачи llm_judge получат 0.0.[/yellow]"
        )
    report = run_benchmark(
        tasks,
        models,
        judge=judge,
        judge_model=judge_model,
        dataset=str(args.dataset),
        on_task=lambda record: _print_task(console, record),
    )
    render_table(report, console)
    save_report(args.output, report)
    console.print(f"Лог прогона: {args.output}")
    return 0


def _run_task(provider: BaseProvider, task: Task, judge: BaseProvider | None) -> TaskRun:
    """Call the model and score the answer. Exceptions become a zero score."""
    try:
        result = provider.complete(task.prompt)
    except Exception as exc:
        return _failed_task(provider.model, task, f"{type(exc).__name__}: {exc}")
    if not result.ok:
        return _from_result(provider.model, task, result, _zero_score(task.eval_type, result.error))
    try:
        score = evaluate(
            task.eval_type,
            result.text,
            task.expected_output,
            judge=judge,
            task_prompt=task.prompt,
        )
    except Exception as exc:
        score = _zero_score(task.eval_type, f"{type(exc).__name__}: {exc}")
    return _from_result(provider.model, task, result, score)


def _from_result(model: str, task: Task, result: ProviderResult, score: Score) -> TaskRun:
    """Combine a provider result and a score into one log row."""
    return TaskRun(
        model=model,
        task_id=task.id,
        category=task.category,
        eval_type=task.eval_type,
        evaluator=score.evaluator,
        score=score.score,
        latency_sec=result.latency_sec,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=result.cost_usd,
        judge_cost_usd=score.cost_usd,
        ok=result.ok,
        error=result.error,
        detail=score.detail,
        response=result.text,
    )


def _failed_task(model: str, task: Task, error: str) -> TaskRun:
    """Record a task that never received a model answer."""
    return TaskRun(
        model=model,
        task_id=task.id,
        category=task.category,
        eval_type=task.eval_type,
        evaluator=task.eval_type,
        score=0.0,
        latency_sec=0.0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        judge_cost_usd=0.0,
        ok=False,
        error=error,
        detail=error,
        response="",
    )


def _zero_score(eval_type: str, detail: str | None) -> Score:
    """Build a zero score when the answer cannot be judged."""
    return Score(score=0.0, detail=detail or "model call failed", evaluator=eval_type)


def _print_task(console: Console, record: TaskRun) -> None:
    """Print one progress line so a long run is not silent."""
    status = "ok" if record.ok else "fail"
    console.print(
        f"{record.model}  {record.task_id}  {status}  "
        f"score={record.score:.2f}  {record.latency_sec:.2f}s  "
        f"${record.cost_usd:.6f}"
    )


def _now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _configure_stdout() -> None:
    """Ask the Windows console to print the table as UTF-8."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    """Build the CLI for the benchmark entry point."""
    parser = argparse.ArgumentParser(description="Compare LLMs on the mobile-gamedev eval set.")
    parser.add_argument("--models", default=None, help="Comma-separated model ids. Defaults to BENCHMARK_MODELS.")
    parser.add_argument("--judge", default=None, help="Judge model id. Defaults to JUDGE_MODEL or gpt-4o-mini.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "latest_run.json")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
