"""Юнит-тесты пайплайна, проверки solved, квантилей и экономики (Чекпоинт №3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.economics import (
    ServerConfig,
    build_quantile_table,
    compute_quantile,
    compute_server_economics,
    find_breakeven_single_server,
    plot_cost_comparison,
    server_total_monthly_cost,
    summarize_api_economics,
)
from src.pipeline import (
    ArticleDiff,
    MODEL_SPECS,
    PipelineRunRecord,
    WikiWeaverPipeline,
    build_unified_diff,
    compute_call_cost_usd,
    evaluate_solved,
    expected_pipeline_action,
    extract_json_object,
)


def _make_dummy_run(
    case_id: str = "T01",
    model: str = "qwen/qwen3-30b-a3b-instruct-2507",
    solved: bool = True,
    duration_sec: float = 5.0,
    input_tokens: int = 2000,
    output_tokens: int = 500,
    cost_usd: float = 0.00033,
    num_calls: int = 2,
) -> PipelineRunRecord:
    return PipelineRunRecord(
        case_id=case_id,
        category="typical",
        model=model,
        status="ok",
        expected_action="update",
        predicted_action="update",
        expected_articles=["services/auth-service.md"],
        target_articles=["services/auth-service.md"],
        solved=solved,
        solved_reason="ok",
        duration_sec=duration_sec,
        tool_exec_duration_sec=0.002,
        num_calls=num_calls,
        num_retries=0,
        num_tool_calls=3,
        verifier_verdict="pass",
        verifier_issues=[],
        revision_applied=False,
        input_tokens=input_tokens,
        cached_input_tokens=0,
        uncached_input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=0,
        total_tokens=input_tokens + output_tokens,
        cost_usd=cost_usd,
        provider_reported_cost_usd=cost_usd,
    )


def test_compute_call_cost_no_double_count_for_cache() -> None:
    spec = MODEL_SPECS["openai/gpt-6-luna"]
    # 10 000 входных, из них 4 000 из кэша -> 6 000 по $0.10/1M + 4 000 по $0.01/1M + 1 000 выход по $0.50/1M
    cost = compute_call_cost_usd(
        spec=spec,
        input_tokens=10000,
        cached_input_tokens=4000,
        output_tokens=1000,
    )
    expected = (6000 * 0.10 + 4000 * 0.01 + 1000 * 0.50) / 1_000_000.0
    assert cost == pytest.approx(expected)


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"action": "clarify"}') == {"action": "clarify"}
    fenced = 'Ответ:\n```json\n{"action": "update", "target_articles": ["a.md"]}\n```'
    assert extract_json_object(fenced)["action"] == "update"


def test_vault_navigation_tools_and_project_memory() -> None:
    vault_dir = Path(__file__).resolve().parents[1] / "data" / "sample_vault"
    mem_path = Path(__file__).resolve().parents[1] / "data" / "project_memory.md"
    pipe = WikiWeaverPipeline(vault_dir=vault_dir, memory_path=mem_path, api_key="test-dummy-key")
    assert "OrderFlow" in pipe.project_memory

    s_out = pipe.execute_vault_tool("search_vault", {"query": "Kong rate limit 429"})
    assert "api-gateway.md" in s_out or "rate-limit-debt.md" in s_out

    f_out = pipe.execute_vault_tool("follow_wikilinks", {"path": "architecture/api-gateway.md"})
    assert "tech-debt/rate-limit-debt.md" in f_out
    assert "services/auth-service.md" in f_out

    b_out = pipe.execute_vault_tool("get_backlinks", {"path": "architecture/api-gateway.md"})
    assert "tech-debt/rate-limit-debt.md" in b_out
    assert "architecture/system-overview.md" in b_out

    r_out = pipe.execute_vault_tool("read_article", {"path": "auth-service"})
    assert "services/auth-service.md" in r_out


def test_evaluate_solved_for_update_create_and_clarify() -> None:
    existing = {"services/auth-service.md", "architecture/api-gateway.md", "tech-debt/rate-limit-debt.md"}

    # 1. Мульти-статейный update (H01): должны быть диффы для обеих эталонных статей
    case_h01 = {
        "id": "H01",
        "expected_action": "update",
        "expected_articles": ["architecture/api-gateway.md", "tech-debt/rate-limit-debt.md"],
    }
    partial_diff = [
        ArticleDiff(
            path="architecture/api-gateway.md",
            is_new=False,
            updated_markdown="# API\n\nНовое",
            unified_diff=build_unified_diff("architecture/api-gateway.md", "# API\n", "# API\n\nНовое"),
        )
    ]
    ok_partial, _ = evaluate_solved(case_h01, "ok", "update", partial_diff, [], existing)
    assert not ok_partial

    full_diff = partial_diff + [
        ArticleDiff(
            path="tech-debt/rate-limit-debt.md",
            is_new=False,
            updated_markdown="# Debt\n\nЗакрыт",
            unified_diff=build_unified_diff("tech-debt/rate-limit-debt.md", "# Debt\n", "# Debt\n\nЗакрыт"),
        )
    ]
    ok_full, _ = evaluate_solved(case_h01, "ok", "update", full_diff, [], existing)
    assert ok_full

    # 2. Новая статья (E01)
    case_e01 = {"id": "E01", "expected_action": "create_new", "expected_articles": []}
    new_diff = [
        ArticleDiff(
            path="services/cdek-delivery.md",
            is_new=True,
            updated_markdown="# СДЭК\n\n## Тарифы\nОписание",
            unified_diff=build_unified_diff("services/cdek-delivery.md", None, "# СДЭК\n\n## Тарифы\nОписание"),
        )
    ]
    ok_new, _ = evaluate_solved(case_e01, "ok", "create_new", new_diff, [], existing)
    assert ok_new

    # 3. Неполные данные (E05 -> clarify)
    case_e05 = {"id": "E05", "expected_action": "create_new", "expected_articles": []}
    assert expected_pipeline_action(case_e05) == "clarify"
    ok_clarify, _ = evaluate_solved(
        case_e05, "ok", "clarify", [], ["Какой сервис затронут?", "Что именно исправлено?"], existing
    )
    assert ok_clarify


def test_quantiles_sum_before_percentile() -> None:
    # Проверяем, что для "Всего токенов" сначала складываются вход+выход запуска, а затем берутся квантили
    r1 = _make_dummy_run(case_id="T01", input_tokens=100, output_tokens=900)  # total = 1000
    r2 = _make_dummy_run(case_id="T02", input_tokens=800, output_tokens=200)  # total = 1000
    table = {row.metric: row for row in build_quantile_table([r1, r2])}
    assert table["Всего токенов"].p50 == 1000.0
    assert table["Всего токенов"].p95 == 1000.0
    # Хотя сумма p50(вход)=450 + p50(выход)=550 совпала бы на медиане, для p95: 765 + 865 = 1630 != 1000!
    assert table["Входные токены"].p95 + table["Выходные токены"].p95 > table["Всего токенов"].p95
    assert compute_quantile([10.0, 20.0, 30.0], 0.5) == 20.0


def test_api_and_server_economics_and_plot() -> None:
    runs = [
        _make_dummy_run(case_id=f"T{i:02d}", solved=(i < 9), cost_usd=0.001)
        for i in range(10)
    ]
    # 10 запусков по $0.001 = $0.01, решено 9 -> одна решённая задача = $0.01 / 9
    summary = summarize_api_economics("qwen/qwen3-30b-a3b-instruct-2507", runs, pilot_monthly_tasks=150)
    assert summary["num_runs"] == 10
    assert summary["num_solved"] == 9
    assert summary["avg_var_cost_per_solved_usd"] == pytest.approx(0.01 / 9.0, abs=1e-6)

    # Если не решено ни одной задачи — стоимость решения None
    unsolved_runs = [_make_dummy_run(solved=False, cost_usd=0.002)]
    zero_summary = summarize_api_economics("openai/gpt-6-luna", unsolved_runs)
    assert zero_summary["avg_var_cost_per_solved_usd"] is None

    srv = compute_server_economics(runs, cfg=ServerConfig())
    assert srv["vram_justification"]["fits_single_gpu"] is True
    assert srv["costs"]["fixed_monthly_usd"] > 500.0
    assert srv["capacity"]["max_solved_per_month_workhours"] > 1000

    # Ступенчатая покупка второго сервера за пределами мощности
    cap = srv["capacity"]["max_solved_per_month_workhours"]
    fix = srv["costs"]["fixed_monthly_usd"]
    var = srv["costs"]["var_cost_per_solved_usd"]
    assert server_total_monthly_cost(cap, fix, var, cap) == pytest.approx(fix + var * cap)
    assert server_total_monthly_cost(cap + 1, fix, var, cap) == pytest.approx(2 * fix + var * (cap + 1))

    assert find_breakeven_single_server(600.0, 0.0001, 0.0011) == pytest.approx(600_000.0)

    chart_file = Path(__file__).resolve().parents[1] / "results" / "_pytest_tmp_chart.png"
    try:
        breakevens = plot_cost_comparison([summary], srv, chart_file)
        assert chart_file.exists()
        assert "qwen/qwen3-30b-a3b-instruct-2507" in breakevens
    finally:
        if chart_file.exists():
            chart_file.unlink()
