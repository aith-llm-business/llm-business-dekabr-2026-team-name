"""Запуск эксперимента Чекпоинта №3: прогон 3 моделей, журнал, квантили, TCO и график."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
from typing import Any

from src.economics import (
    ServerConfig,
    compute_server_economics,
    plot_cost_comparison,
    summarize_api_economics,
)
from src.pipeline import (
    ArticleDiff,
    LLMCallRecord,
    MODEL_SPECS,
    PipelineRunRecord,
    ToolStepRecord,
    WikiWeaverPipeline,
)

DEFAULT_MODELS = [
    "openai/gpt-6-luna",
    "deepseek/deepseek-v3.2",
    "qwen/qwen3-30b-a3b-instruct-2507",
]


def _run_model_suite(
    vault_dir: Path,
    cases: list[dict[str, Any]],
    model_id: str,
    case_workers: int = 1,
) -> list[PipelineRunRecord]:
    """Прогоняет весь набор кейсов для одной модели, сохраняя исходный порядок."""
    pipeline = WikiWeaverPipeline(vault_dir=vault_dir)
    total = len(cases)
    if case_workers <= 1:
        records: list[PipelineRunRecord] = []
        for idx, case in enumerate(cases, start=1):
            rec = pipeline.run_case(case, model_id)
            records.append(rec)
            print(
                f"[{model_id}] ({idx}/{total}) {rec.case_id}: "
                f"status={rec.status} action={rec.predicted_action} solved={rec.solved} "
                f"dt={rec.duration_sec:.2f}s calls={rec.num_calls} tools={rec.num_tool_calls} "
                f"ver={rec.verifier_verdict}(rev={rec.revision_applied}) "
                f"tok={rec.total_tokens} (in={rec.input_tokens}, cache={rec.cached_input_tokens}, out={rec.output_tokens}) "
                f"cost=${rec.cost_usd:.6f}",
                flush=True,
            )
        return records

    ordered: list[PipelineRunRecord | None] = [None] * total
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=case_workers) as pool:
        fut_to_idx = {
            pool.submit(pipeline.run_case, case, model_id): i
            for i, case in enumerate(cases)
        }
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            rec = fut.result()
            ordered[i] = rec
            done_cnt += 1
            print(
                f"[{model_id}] ({done_cnt}/{total}) {rec.case_id}: "
                f"status={rec.status} action={rec.predicted_action} solved={rec.solved} "
                f"dt={rec.duration_sec:.2f}s calls={rec.num_calls} tools={rec.num_tool_calls} "
                f"ver={rec.verifier_verdict}(rev={rec.revision_applied}) "
                f"tok={rec.total_tokens} (in={rec.input_tokens}, cache={rec.cached_input_tokens}, out={rec.output_tokens}) "
                f"cost=${rec.cost_usd:.6f}",
                flush=True,
            )
    return [r for r in ordered if r is not None]


def load_runs_from_jsonl(log_path: Path) -> list[PipelineRunRecord]:
    """Загружает ранее сохранённый журнал запусков из JSONL для пересчёта таблиц и графика."""
    records: list[PipelineRunRecord] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        calls = [LLMCallRecord(**c) for c in raw.pop("calls", [])]
        diffs = [ArticleDiff(**d) for d in raw.pop("diffs", [])]
        tools = [ToolStepRecord(**t) for t in raw.pop("tool_trace", [])]
        records.append(PipelineRunRecord(**raw, calls=calls, diffs=diffs, tool_trace=tools))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Чекпоинт №3: замер экономики LLM-пайплайна WikiWeaver."
    )
    parser.add_argument("--vault", default="data/sample_vault", help="Путь к тестовому Obsidian vault")
    parser.add_argument("--golden", default="data/golden_set.json", help="Путь к golden_set.json")
    parser.add_argument("--log-out", default="results/runs_log.jsonl", help="Путь к журналу запусков (JSONL)")
    parser.add_argument(
        "--summary-out",
        default="results/checkpoint3_summary.json",
        help="Путь к сводному JSON с квантилями и экономикой",
    )
    parser.add_argument(
        "--plot-out",
        default="results/cost_vs_load.png",
        help="Путь к графику сравнения стоимости API и сервера",
    )
    parser.add_argument(
        "--pilot-tasks",
        type=int,
        default=150,
        help="Ожидаемое число решённых задач в месяц для пилота",
    )
    parser.add_argument(
        "--parallel-models",
        action="store_true",
        help="Запускать разные модели параллельно",
    )
    parser.add_argument(
        "--case-workers",
        type=int,
        default=1,
        help="Число параллельных воркеров внутри одной модели (по умолчанию 1)",
    )
    parser.add_argument(
        "--from-log",
        action="store_true",
        help="Не вызывать API, а пересчитать статистику и график по существующему --log-out",
    )
    args = parser.parse_args()

    vault_dir = Path(args.vault)
    golden_path = Path(args.golden)
    log_path = Path(args.log_out)
    summary_path = Path(args.summary_out)
    plot_path = Path(args.plot_out)

    cases: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
    model_ids = list(DEFAULT_MODELS)

    if args.from_log:
        all_runs = load_runs_from_jsonl(log_path)
    else:
        socket.getaddrinfo("openrouter.ai", 443)
        runs_by_model: dict[str, list[PipelineRunRecord]] = {}
        if args.parallel_models:
            with ThreadPoolExecutor(max_workers=len(model_ids)) as pool:
                fut_map = {
                    pool.submit(_run_model_suite, vault_dir, cases, mid, args.case_workers): mid
                    for mid in model_ids
                }
                for fut in as_completed(fut_map):
                    mid = fut_map[fut]
                    runs_by_model[mid] = fut.result()
        else:
            for mid in model_ids:
                runs_by_model[mid] = _run_model_suite(vault_dir, cases, mid, args.case_workers)

        all_runs = []
        for mid in model_ids:
            all_runs.extend(runs_by_model[mid])

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fh:
            for rec in all_runs:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    api_summaries: list[dict[str, Any]] = []
    for mid in model_ids:
        m_runs = [r for r in all_runs if r.model == mid]
        api_summaries.append(
            summarize_api_economics(
                model_id=mid,
                runs=m_runs,
                pilot_monthly_tasks=args.pilot_tasks,
                fixed_monthly_usd=0.0,
            )
        )

    server_cfg = ServerConfig()
    os_runs = [r for r in all_runs if r.model == server_cfg.model_id]
    server_econ = compute_server_economics(os_runs, cfg=server_cfg)
    breakevens = plot_cost_comparison(api_summaries, server_econ, plot_path)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tariff_snapshot_date": "2026-12-28",
        "currency": "USD",
        "pilot_monthly_tasks": args.pilot_tasks,
        "models_metadata": {
            mid: {
                "display_name": MODEL_SPECS[mid].display_name,
                "vendor": MODEL_SPECS[mid].vendor,
                "is_open_source": MODEL_SPECS[mid].is_open_source,
                "input_price_per_m_usd": MODEL_SPECS[mid].input_price_per_m,
                "cached_input_price_per_m_usd": MODEL_SPECS[mid].cached_input_price_per_m,
                "output_price_per_m_usd": MODEL_SPECS[mid].output_price_per_m,
                "request_params": MODEL_SPECS[mid].request_params,
                "weights_url": MODEL_SPECS[mid].weights_url,
                "license_name": MODEL_SPECS[mid].license_name,
                "license_url": MODEL_SPECS[mid].license_url,
            }
            for mid in model_ids
        },
        "api_economics": api_summaries,
        "self_hosted_server": server_econ,
        "breakeven_analysis": breakevens,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Сводка Чекпоинта №3 ===")
    for item in api_summaries:
        print(
            f"  {item['display_name']} ({item['model_id']}): "
            f"решено {item['num_solved']}/{item['num_runs']}, "
            f"расход на набор=${item['total_dataset_cost_usd']:.6f}, "
            f"за 1 решённую=${item['avg_var_cost_per_solved_usd']:.6f}, "
            f"бюджет пилота ({args.pilot_tasks}/мес)=${item['pilot_monthly_budget_usd']:.4f}"
        )
    print(
        f"  Сервер {server_econ['server_config']['name']}: "
        f"фикс=${server_econ['costs']['fixed_monthly_usd']:.2f}/мес, "
        f"перем=${server_econ['costs']['var_cost_per_solved_usd']:.6f}/задачу, "
        f"мощность (раб. часы)={server_econ['capacity']['max_solved_per_month_workhours']:,} задач/мес"
    )
    print(f"Журнал: {log_path}")
    print(f"Сводка: {summary_path}")
    print(f"График: {plot_path}")


if __name__ == "__main__":
    main()
