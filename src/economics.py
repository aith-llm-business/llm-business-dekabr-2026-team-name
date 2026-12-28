"""Расчёт квантилей, экономики API, TCO собственного сервера и построение графика."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

from src.pipeline import MODEL_SPECS, PipelineRunRecord

matplotlib.use("Agg")


@dataclass(frozen=True)
class QuantileRow:
    """Квантили p50, p90, p95 по одному показателю запуска."""

    metric: str
    p50: float
    p90: float
    p95: float
    mean: float
    min_val: float
    max_val: float


@dataclass(frozen=True)
class ServerConfig:
    """Параметры собственного сервера для запуска Qwen3-30B-A3B-Instruct-2507 (FP8, vLLM)."""

    name: str = "1× NVIDIA L40S 48GB (2U Enterprise Server, vLLM FP8)"
    model_id: str = "qwen/qwen3-30b-a3b-instruct-2507"
    vram_total_gb: float = 48.0
    weights_fp8_gb: float = 31.2
    runtime_overhead_gb: float = 3.5
    kv_bytes_per_token_bf16: int = 98304  # 48 layers * 2 * 4 KV-heads * 128 dim * 2 bytes
    purchase_cost_usd: float = 14400.0
    useful_life_months: int = 36
    colocation_monthly_usd: float = 95.0
    maintenance_monthly_usd: float = 100.0
    electricity_usd_per_kwh: float = 0.12
    idle_power_kw: float = 0.18
    load_power_kw: float = 0.53  # +0.35 kW (350W TDP L40S) под нагрузкой инференса
    hours_per_month_total: float = 720.0
    working_days_per_month: int = 22
    working_hours_per_day: float = 8.0
    max_utilization_for_sla: float = 0.50  # запас 50% на пики и очереди в рабочие часы
    prefill_tok_per_sec: float = 6000.0
    single_stream_decode_tok_per_sec: float = 75.0
    batched_decode_tok_per_sec: float = 195.0  # непрерывный батчинг vLLM на L40S FP8
    per_call_overhead_sec: float = 0.05
    external_services_per_task_usd: float = 0.0


def compute_quantile(values: list[float], q: float) -> float:
    """Вычисляет квантиль методом линейной интерполяции (Hyndman–Fan Type 7)."""
    if not values:
        raise ValueError("Список значений для расчёта квантиля пуст")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Квантиль q должен быть в [0, 1], получено: {q}")
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def build_quantile_table(runs: list[PipelineRunRecord]) -> list[QuantileRow]:
    """Строит таблицу p50/p90/p95 для времени, входных, выходных и суммарных токенов."""
    durations = [r.duration_sec for r in runs]
    inputs = [float(r.input_tokens) for r in runs]
    outputs = [float(r.output_tokens) for r in runs]
    # Важно по заданию: сначала складываем вход и выход каждого запуска, затем квантили
    totals = [float(r.input_tokens + r.output_tokens) for r in runs]

    rows: list[QuantileRow] = []
    for label, arr, digits in [
        ("Время, с", durations, 2),
        ("Входные токены", inputs, 1),
        ("Выходные токены", outputs, 1),
        ("Всего токенов", totals, 1),
    ]:
        rows.append(
            QuantileRow(
                metric=label,
                p50=round(compute_quantile(arr, 0.50), digits),
                p90=round(compute_quantile(arr, 0.90), digits),
                p95=round(compute_quantile(arr, 0.95), digits),
                mean=round(sum(arr) / len(arr), digits),
                min_val=round(min(arr), digits),
                max_val=round(max(arr), digits),
            )
        )
    return rows


def summarize_api_economics(
    model_id: str,
    runs: list[PipelineRunRecord],
    pilot_monthly_tasks: int = 150,
    fixed_monthly_usd: float = 0.0,
) -> dict[str, Any]:
    """Считает сводную экономику решения задачи для одной модели по API."""
    spec = MODEL_SPECS[model_id]
    num_runs = len(runs)
    num_errors = sum(1 for r in runs if r.status != "ok")
    num_retries = sum(r.num_retries for r in runs)
    num_solved = sum(1 for r in runs if r.solved)
    total_llm_calls = sum(r.num_calls for r in runs)
    total_tool_calls = sum(r.num_tool_calls for r in runs)
    revisions_triggered = sum(1 for r in runs if r.revision_applied)
    total_cached_tokens = sum(r.cached_input_tokens for r in runs)
    total_cost = round(sum(r.cost_usd for r in runs), 6)
    provider_total_cost = round(sum(r.provider_reported_cost_usd for r in runs), 6)

    if num_solved > 0:
        var_cost_per_solved = total_cost / num_solved
        monthly_budget = fixed_monthly_usd + var_cost_per_solved * pilot_monthly_tasks
        full_cost_per_solved = monthly_budget / pilot_monthly_tasks
    else:
        var_cost_per_solved = None
        monthly_budget = None
        full_cost_per_solved = None

    quantiles = [asdict(q) for q in build_quantile_table(runs)] if runs else []

    return {
        "model_id": model_id,
        "display_name": spec.display_name,
        "is_open_source": spec.is_open_source,
        "num_runs": num_runs,
        "num_errors": num_errors,
        "num_retries": num_retries,
        "num_solved": num_solved,
        "solve_rate": round(num_solved / num_runs, 4) if num_runs else 0.0,
        "total_llm_calls": total_llm_calls,
        "mean_llm_calls_per_run": round(total_llm_calls / num_runs, 2) if num_runs else 0.0,
        "total_tool_calls": total_tool_calls,
        "mean_tool_calls_per_run": round(total_tool_calls / num_runs, 2) if num_runs else 0.0,
        "verifier_revisions_triggered": revisions_triggered,
        "total_cached_input_tokens": total_cached_tokens,
        "total_dataset_cost_usd": total_cost,
        "provider_reported_dataset_cost_usd": provider_total_cost,
        "avg_var_cost_per_solved_usd": (
            round(var_cost_per_solved, 6) if var_cost_per_solved is not None else None
        ),
        "fixed_monthly_usd": fixed_monthly_usd,
        "pilot_monthly_tasks": pilot_monthly_tasks,
        "pilot_monthly_budget_usd": (
            round(monthly_budget, 4) if monthly_budget is not None else None
        ),
        "pilot_full_cost_per_solved_usd": (
            round(full_cost_per_solved, 6) if full_cost_per_solved is not None else None
        ),
        "quantiles": quantiles,
    }


def compute_server_economics(
    open_source_runs: list[PipelineRunRecord],
    cfg: ServerConfig | None = None,
    max_concurrent_seqs: int = 8,
) -> dict[str, Any]:
    """Считает постоянные/переменные затраты, VRAM и потолок мощности сервера."""
    cfg = cfg or ServerConfig()
    num_runs = len(open_source_runs)
    num_solved = sum(1 for r in open_source_runs if r.solved)
    if num_runs == 0 or num_solved == 0:
        raise ValueError("Для расчёта сервера нужен хотя бы один решённый запуск open-source модели")

    runs_per_solved = num_runs / num_solved
    mean_calls = sum(r.num_calls for r in open_source_runs) / num_runs
    mean_in = sum(r.input_tokens for r in open_source_runs) / num_runs
    mean_out = sum(r.output_tokens for r in open_source_runs) / num_runs
    p95_total_tok = compute_quantile(
        [float(r.input_tokens + r.output_tokens) for r in open_source_runs], 0.95
    )
    single_call_totals = [
        float(c.total_tokens) for r in open_source_runs for c in r.calls if c.total_tokens > 0
    ]
    p95_call_tok = (
        compute_quantile(single_call_totals, 0.95)
        if single_call_totals
        else p95_total_tok / max(1.0, mean_calls)
    )

    # Расчёт VRAM на пиковый контекст одного активного вызова при параллельной обработке max_concurrent_seqs запросов
    seq_ctx_budget = max(4096, int(math.ceil(p95_call_tok / 512.0) * 512))
    kv_cache_gb = (
        max_concurrent_seqs * seq_ctx_budget * cfg.kv_bytes_per_token_bf16
    ) / (1024.0**3)
    vram_required_gb = cfg.weights_fp8_gb + cfg.runtime_overhead_gb + kv_cache_gb

    # Постоянные месячные затраты сервера (не зависят от числа запросов)
    depreciation_monthly = cfg.purchase_cost_usd / cfg.useful_life_months
    idle_energy_kwh = cfg.idle_power_kw * cfg.hours_per_month_total
    idle_electricity_monthly = idle_energy_kwh * cfg.electricity_usd_per_kwh
    fixed_monthly_usd = (
        depreciation_monthly
        + cfg.colocation_monthly_usd
        + cfg.maintenance_monthly_usd
        + idle_electricity_monthly
    )

    # Время работы GPU и переменные затраты на 1 решённую задачу
    single_run_latency_sec = (
        mean_calls * cfg.per_call_overhead_sec
        + (mean_in / cfg.prefill_tok_per_sec)
        + (mean_out / cfg.single_stream_decode_tok_per_sec)
    )
    # Эффективное GPU-время на 1 запуск при непрерывном батчинге vLLM
    batched_gpu_sec_per_run = (
        mean_calls * cfg.per_call_overhead_sec
        + (mean_in / cfg.prefill_tok_per_sec)
        + (mean_out / cfg.batched_decode_tok_per_sec)
    )
    gpu_sec_per_solved = batched_gpu_sec_per_run * runs_per_solved

    dynamic_power_kw = max(0.0, cfg.load_power_kw - cfg.idle_power_kw)
    dynamic_kwh_per_solved = dynamic_power_kw * (gpu_sec_per_solved / 3600.0)
    var_electricity_per_solved_usd = dynamic_kwh_per_solved * cfg.electricity_usd_per_kwh
    var_cost_per_solved_usd = var_electricity_per_solved_usd + cfg.external_services_per_task_usd

    # Месячная мощность одного сервера с учётом рабочих часов, пиков и доли нерешённых попыток
    active_work_hours = cfg.working_days_per_month * cfg.working_hours_per_day
    usable_gpu_sec_workhours = active_work_hours * 3600.0 * cfg.max_utilization_for_sla
    max_solved_workhours = int(math.floor(usable_gpu_sec_workhours / gpu_sec_per_solved))

    # Теоретический потолок при круглосуточной очереди 24/7 (с запасом 75% утилизации)
    usable_gpu_sec_24_7 = cfg.hours_per_month_total * 3600.0 * 0.75
    max_solved_24_7 = int(math.floor(usable_gpu_sec_24_7 / gpu_sec_per_solved))

    return {
        "server_config": asdict(cfg),
        "measured_workload": {
            "num_runs": num_runs,
            "num_solved": num_solved,
            "runs_per_solved": round(runs_per_solved, 4),
            "mean_calls_per_run": round(mean_calls, 2),
            "mean_input_tokens_per_run": round(mean_in, 1),
            "mean_output_tokens_per_run": round(mean_out, 1),
            "p95_total_tokens_per_run": round(p95_total_tok, 1),
            "p95_single_call_tokens": round(p95_call_tok, 1),
            "est_single_stream_latency_sec": round(single_run_latency_sec, 2),
            "batched_gpu_sec_per_run": round(batched_gpu_sec_per_run, 3),
            "batched_gpu_sec_per_solved": round(gpu_sec_per_solved, 3),
        },
        "vram_justification": {
            "max_concurrent_seqs": max_concurrent_seqs,
            "seq_ctx_budget_tokens": seq_ctx_budget,
            "weights_fp8_gb": cfg.weights_fp8_gb,
            "runtime_overhead_gb": cfg.runtime_overhead_gb,
            "kv_cache_gb": round(kv_cache_gb, 2),
            "total_vram_required_gb": round(vram_required_gb, 2),
            "vram_available_gb": cfg.vram_total_gb,
            "fits_single_gpu": vram_required_gb <= cfg.vram_total_gb,
        },
        "costs": {
            "depreciation_monthly_usd": round(depreciation_monthly, 2),
            "colocation_monthly_usd": round(cfg.colocation_monthly_usd, 2),
            "maintenance_monthly_usd": round(cfg.maintenance_monthly_usd, 2),
            "idle_electricity_monthly_usd": round(idle_electricity_monthly, 2),
            "fixed_monthly_usd": round(fixed_monthly_usd, 2),
            "var_electricity_per_solved_usd": round(var_electricity_per_solved_usd, 8),
            "external_services_per_solved_usd": cfg.external_services_per_task_usd,
            "var_cost_per_solved_usd": round(var_cost_per_solved_usd, 8),
        },
        "capacity": {
            "active_work_hours_per_month": active_work_hours,
            "max_utilization_for_sla": cfg.max_utilization_for_sla,
            "max_solved_per_month_workhours": max_solved_workhours,
            "max_solved_per_month_24_7": max_solved_24_7,
        },
    }


def server_total_monthly_cost(
    q_tasks: float,
    fixed_per_server_usd: float,
    var_per_solved_usd: float,
    max_capacity_per_server: int,
) -> float:
    """Полные месячные расходы на сервер(ы) с учётом покупки доп. серверов выше мощности."""
    if q_tasks <= 0:
        return fixed_per_server_usd
    num_servers = max(1, int(math.ceil(q_tasks / max_capacity_per_server)))
    return num_servers * fixed_per_server_usd + var_per_solved_usd * q_tasks


def find_breakeven_single_server(
    fixed_server_usd: float,
    var_server_usd: float,
    var_api_usd: float,
) -> float | None:
    """Возвращает теоретическую точку пересечения 1 сервера и API (без ограничения мощности)."""
    slope_diff = var_api_usd - var_server_usd
    if slope_diff <= 0:
        return None
    return fixed_server_usd / slope_diff


def plot_cost_comparison(
    api_summaries: list[dict[str, Any]],
    server_econ: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Строит график полных месячных расходов от числа решённых задач в месяц."""
    fixed_srv = float(server_econ["costs"]["fixed_monthly_usd"])
    var_srv = float(server_econ["costs"]["var_cost_per_solved_usd"])
    q_max_work = int(server_econ["capacity"]["max_solved_per_month_workhours"])
    q_max_24_7 = int(server_econ["capacity"]["max_solved_per_month_24_7"])
    pilot_q = int(api_summaries[0]["pilot_monthly_tasks"])

    # Определим точки пересечения с 1 сервером (теоретические и фактические со ступеньками)
    breakevens: dict[str, Any] = {}
    valid_apis = [s for s in api_summaries if s["avg_var_cost_per_solved_usd"] is not None]
    for s in valid_apis:
        mid = s["model_id"]
        v_api = float(s["avg_var_cost_per_solved_usd"])
        q_star_1 = find_breakeven_single_server(fixed_srv, var_srv, v_api)
        # Проверим, достигается ли экономия с учётом ступенчатой докупки серверов при Q <= 3 * q_max_work
        within_work_cap = q_star_1 is not None and q_star_1 <= q_max_work
        within_24_7_cap = q_star_1 is not None and q_star_1 <= q_max_24_7
        breakevens[mid] = {
            "theoretical_single_server_breakeven_tasks": (
                round(q_star_1, 1) if q_star_1 is not None else None
            ),
            "economical_within_workhours_capacity": within_work_cap,
            "economical_within_24_7_capacity": within_24_7_cap,
        }

    # Диапазон оси X: покрывает предел мощности в рабочие часы (2.2x для показа ступеньки 2-го сервера)
    # и если есть реальная точка пересечения в пределах разумного масштаба, захватывает её
    x_max = int(q_max_work * 2.25)
    step = max(250, x_max // 800)
    xs = list(range(0, x_max + step, step))
    if q_max_work not in xs:
        xs.append(q_max_work)
        xs.append(q_max_work + 1)
        xs.sort()

    fig, (ax_main, ax_zoom) = plt.subplots(
        1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    colors = {
        "openai/gpt-6-luna": "#1f77b4",
        "deepseek/deepseek-v3.2": "#2ca02c",
        "qwen/qwen3-30b-a3b-instruct-2507": "#ff7f0e",
    }

    for s in valid_apis:
        mid = s["model_id"]
        v_api = float(s["avg_var_cost_per_solved_usd"])
        f_api = float(s["fixed_monthly_usd"])
        ys_api = [f_api + v_api * x for x in xs]
        label = f"API: {s['display_name']} (${v_api:.5f}/задачу)"
        ax_main.plot(xs, ys_api, label=label, color=colors.get(mid), linewidth=2.2)

    # Линия собственного сервера (ступенчатая за пределами мощности Q_max_work)
    ys_srv = [
        server_total_monthly_cost(x, fixed_srv, var_srv, q_max_work) for x in xs
    ]
    ax_main.plot(
        xs,
        ys_srv,
        label=f"Свой сервер: 1..N× L40S 48GB (${fixed_srv:.0f}/мес фикс на сервер)",
        color="#d62728",
        linewidth=2.5,
    )

    # Вертикальные линии: ожидаемая нагрузка пилота и предел мощности 1 сервера
    ax_main.axvline(
        pilot_q,
        color="#6a3d9a",
        linestyle=":",
        linewidth=1.8,
        label=f"Ожидаемая нагрузка пилота ({pilot_q} задач/мес)",
    )
    ax_main.axvline(
        q_max_work,
        color="#555555",
        linestyle="--",
        linewidth=1.8,
        label=f"Предел мощности 1 сервера в раб. часы ({q_max_work:,} задач/мес)",
    )

    # Отметим пересечения, если какое-то попало в диапазон графика
    for s in valid_apis:
        mid = s["model_id"]
        v_api = float(s["avg_var_cost_per_solved_usd"])
        # Ищем первое x > 0, где сервер становится дешевле API с учётом ступенек
        cross_x = None
        for x in xs[1:]:
            c_srv = server_total_monthly_cost(x, fixed_srv, var_srv, q_max_work)
            c_api = float(s["fixed_monthly_usd"]) + v_api * x
            if c_srv <= c_api:
                cross_x = x
                break
        if cross_x is not None:
            cross_y = float(s["fixed_monthly_usd"]) + v_api * cross_x
            ax_main.scatter([cross_x], [cross_y], color="#000000", zorder=6, s=55)
            ax_main.annotate(
                f"Пересечение: ~{cross_x:,} задач\n(${cross_y:.0f}/мес)",
                xy=(cross_x, cross_y),
                xytext=(cross_x * 0.72, cross_y + fixed_srv * 0.28),
                arrowprops={"arrowstyle": "->", "color": "#333333"},
                fontsize=8.5,
            )
            breakevens[mid]["stepped_breakeven_tasks"] = cross_x
        else:
            breakevens[mid]["stepped_breakeven_tasks"] = None

    # Наглядная выноска на пределе мощности 1 сервера, если пересечений в пределах мощности нет
    if all(v["stepped_breakeven_tasks"] is None for v in breakevens.values()):
        srv_at_cap = server_total_monthly_cost(q_max_work, fixed_srv, var_srv, q_max_work)
        qwen_api = next(
            (s for s in valid_apis if "qwen" in s["model_id"]), valid_apis[0]
        )
        api_at_cap = float(qwen_api["avg_var_cost_per_solved_usd"]) * q_max_work
        ax_main.annotate(
            f"На пределе 1 сервера ({q_max_work:,} задач/мес):\n"
            f"Сервер = {srv_at_cap:.0f} USD/мес vs Qwen API = {api_at_cap:.1f} USD/мес\n"
            f"(пересечений нет: сервер упирается в мощность\nраньше теоретического порога окупаемости)",
            xy=(q_max_work, srv_at_cap),
            xytext=(q_max_work * 0.14, srv_at_cap + fixed_srv * 0.42),
            arrowprops={"arrowstyle": "->", "color": "#b22222", "lw": 1.4},
            fontsize=8.6,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff8f6", "edgecolor": "#d62728", "alpha": 0.95},
        )

    ax_main.set_title("Полные месячные расходы: API vs собственный сервер L40S", fontsize=11.5, fontweight="bold")
    ax_main.set_xlabel("Число решённых задач в месяц", fontsize=10.5)
    ax_main.set_ylabel("Полные расходы за месяц, USD ($)", fontsize=10.5)
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(loc="upper left", fontsize=8.3)

    # Правая панель: крупный план зоны пилота (0 .. 1 000 решённых задач/мес), чтобы видеть разницу API-моделей
    xs_zoom = list(range(0, 1001, 25))
    for s in valid_apis:
        mid = s["model_id"]
        v_api = float(s["avg_var_cost_per_solved_usd"])
        f_api = float(s["fixed_monthly_usd"])
        ax_zoom.plot(
            xs_zoom,
            [f_api + v_api * x for x in xs_zoom],
            label=s["display_name"],
            color=colors.get(mid),
            linewidth=2.2,
        )
    ax_zoom.axvline(
        pilot_q,
        color="#6a3d9a",
        linestyle=":",
        linewidth=2.0,
        label=f"Пилот: {pilot_q} задач/мес (сервер = ${fixed_srv:.0f}/мес — выше шкалы)",
    )
    sorted_zoom = sorted(
        valid_apis, key=lambda item: float(item["avg_var_cost_per_solved_usd"])
    )
    y_max_zoom = max(float(s["avg_var_cost_per_solved_usd"]) * 1000 for s in valid_apis)
    y_offsets = [-0.055 * y_max_zoom, 0.045 * y_max_zoom, 0.03 * y_max_zoom]
    for idx, s in enumerate(sorted_zoom):
        v_api = float(s["avg_var_cost_per_solved_usd"])
        y_p = float(s["fixed_monthly_usd"]) + v_api * pilot_q
        dy = y_offsets[idx % len(y_offsets)]
        ax_zoom.scatter([pilot_q], [y_p], color=colors.get(s["model_id"]), zorder=6, s=45)
        ax_zoom.annotate(
            f"{s['display_name']}: ${y_p:.3f}",
            xy=(pilot_q, y_p),
            xytext=(pilot_q + 55, max(0.02, y_p + dy)),
            arrowprops={"arrowstyle": "-", "color": colors.get(s["model_id"], "#333333"), "lw": 0.8},
            fontsize=8.3,
        )

    ax_zoom.set_title("Крупный план зоны пилота (0–1 000 задач/мес, только API)", fontsize=11.0, fontweight="bold")
    ax_zoom.set_xlabel("Число решённых задач в месяц", fontsize=10.5)
    ax_zoom.set_ylabel("Полные расходы за месяц, USD ($)", fontsize=10.5)
    ax_zoom.grid(True, alpha=0.3)
    ax_zoom.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return breakevens
