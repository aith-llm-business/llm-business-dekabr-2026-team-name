"""Мультиагентный LLM-пайплайн WikiWeaver (Чекпоинт №3):
1. Навигатор (tool calling: search_vault, read_article, follow_wikilinks, get_backlinks) + память проекта
2. Редактор (генерация Markdown для статей и обновления паспорта проекта + unified diff)
3. Верификатор (проверка diff на додумывания, полноту фактов и валидность [[wikilinks]], до 1 цикла правки)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import difflib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

from src.context_builder.retriever import WikiContextBuilder
from src.context_builder.vault import WIKILINK_RE

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class ModelSpec:
    """Метаданные, настройки и тарифы модели в OpenRouter (USD за 1M токенов)."""

    model_id: str
    display_name: str
    vendor: str
    is_open_source: bool
    input_price_per_m: float
    cached_input_price_per_m: float
    output_price_per_m: float
    request_params: dict[str, Any] = field(default_factory=dict)
    weights_url: str | None = None
    license_name: str | None = None
    license_url: str | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "openai/gpt-6-luna": ModelSpec(
        model_id="openai/gpt-6-luna",
        display_name="OpenAI GPT-6 Luna",
        vendor="OpenAI (via OpenRouter)",
        is_open_source=False,
        input_price_per_m=0.10,
        cached_input_price_per_m=0.01,
        output_price_per_m=0.50,
        request_params={
            "seed": 42,
            "max_tokens": 4096,
            "reasoning": {"effort": "low"},
        },
    ),
    "deepseek/deepseek-v3.2": ModelSpec(
        model_id="deepseek/deepseek-v3.2",
        display_name="DeepSeek V3.2",
        vendor="DeepSeek (via OpenRouter)",
        is_open_source=True,
        input_price_per_m=0.26,
        cached_input_price_per_m=0.13,
        output_price_per_m=0.38,
        request_params={
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 4096,
        },
        weights_url="https://huggingface.co/deepseek-ai/DeepSeek-V3.2",
        license_name="MIT",
        license_url="https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/LICENSE",
    ),
    "qwen/qwen3-30b-a3b-instruct-2507": ModelSpec(
        model_id="qwen/qwen3-30b-a3b-instruct-2507",
        display_name="Qwen3-30B-A3B-Instruct-2507",
        vendor="Qwen / Alibaba (via OpenRouter)",
        is_open_source=True,
        input_price_per_m=0.09,
        cached_input_price_per_m=0.09,
        output_price_per_m=0.30,
        request_params={
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 4096,
        },
        weights_url="https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507",
        license_name="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
    ),
}

NAVIGATOR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_vault",
            "description": (
                "Гибридный поиск (BM25 + char n-gram TF-IDF) по статьям Obsidian vault. "
                "Возвращает найденные статьи, релевантные секции со скорами и ссылки [[wikilinks]]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Поисковый запрос (ключевые сущности, сервис, метрика, процесс)",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Сколько лучших статей вернуть (по умолчанию 3)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_article",
            "description": "Читает полный Markdown-текст статьи Obsidian vault по её относительному пути.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Путь статьи, например 'services/auth-service.md'",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "follow_wikilinks",
            "description": (
                "Переходит по исходящим ссылкам [[wikilinks]] из указанной статьи и возвращает "
                "список связанных статей с их заголовками и кратким превью."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Путь исходной статьи vault",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_backlinks",
            "description": (
                "Находит обратные ссылки (backlinks): какие другие статьи vault ссылаются на указанную статью "
                "через [[wikilinks]], и показывает строки упоминания (помогает не забыть смежные статьи и техдолг)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Путь статьи vault, для которой ищем обратные ссылки",
                    }
                },
                "required": ["path"],
            },
        },
    },
]


@dataclass
class ToolStepRecord:
    """Запись одного вызова инструмента навигации по vault."""

    tool: str
    args: dict[str, Any]
    result_preview: str


@dataclass
class LLMCallRecord:
    """Детализация одного HTTP-вызова LLM внутри запуска пайплайна."""

    step: str
    attempt: int
    status: str  # "ok" | "error"
    http_status: int | None
    provider: str | None
    duration_sec: float
    input_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float
    provider_reported_cost_usd: float | None = None
    tool_calls_requested: int = 0
    error: str | None = None


@dataclass
class ArticleDiff:
    """Сгенерированное обновление или черновик новой статьи Obsidian vault."""

    path: str
    is_new: bool
    updated_markdown: str
    unified_diff: str


@dataclass
class PipelineRunRecord:
    """Полный журнал одного запуска мультиагентного пайплайна по одному запросу."""

    case_id: str
    category: str
    model: str
    status: str  # "ok" | "error"
    expected_action: str
    predicted_action: str | None
    expected_articles: list[str]
    target_articles: list[str]
    solved: bool
    solved_reason: str
    duration_sec: float
    tool_exec_duration_sec: float
    num_calls: int
    num_retries: int
    num_tool_calls: int
    verifier_verdict: str | None
    verifier_issues: list[str]
    revision_applied: bool
    input_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float
    provider_reported_cost_usd: float
    summary: str = ""
    extracted_facts: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    diffs: list[ArticleDiff] = field(default_factory=list)
    memory_diff: str = ""
    tool_trace: list[ToolStepRecord] = field(default_factory=list)
    calls: list[LLMCallRecord] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_env_file(env_path: str | Path = ".env") -> None:
    """Загружает переменные из локального .env в os.environ."""
    path = Path(env_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def compute_call_cost_usd(
    spec: ModelSpec,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> float:
    """Считает стоимость одного вызова по тарифу без двойного учёта кэша."""
    safe_cached = max(0, min(cached_input_tokens, input_tokens))
    uncached = max(0, input_tokens - safe_cached)
    cost = (
        uncached * spec.input_price_per_m
        + safe_cached * spec.cached_input_price_per_m
        + max(0, output_tokens) * spec.output_price_per_m
    ) / 1_000_000.0
    return round(cost, 8)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Извлекает JSON-объект из текстового ответа модели."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Пустой ответ модели")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = JSON_BLOCK_RE.search(text)
    if fenced:
        parsed = json.loads(fenced.group(1))
        if isinstance(parsed, dict):
            return parsed

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        parsed = json.loads(text[first : last + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Не удалось распарсить JSON-объект из ответа модели")


def expected_pipeline_action(case: dict[str, Any]) -> str:
    """Возвращает эталонное действие полного пайплайна для кейса из golden_set."""
    if case["id"] == "E05":
        return "clarify"
    return str(case["expected_action"])


def build_unified_diff(path: str, old_text: str | None, new_text: str) -> str:
    """Строит unified diff для ревью сотрудником."""
    old_lines = [] if old_text is None else old_text.splitlines(keepends=True)
    new_norm = new_text if new_text.endswith("\n") else new_text + "\n"
    new_lines = new_norm.splitlines(keepends=True)
    from_file = "/dev/null" if old_text is None else f"a/{path}"
    to_file = f"b/{path}"
    return "".join(
        difflib.unified_diff(old_lines, new_lines, fromfile=from_file, tofile=to_file)
    )


def evaluate_solved(
    case: dict[str, Any],
    status: str,
    predicted_action: str | None,
    diffs: list[ArticleDiff],
    questions: list[str],
    existing_vault_paths: set[str],
) -> tuple[bool, str]:
    """Заранее заданная детерминированная проверка: решена ли задача."""
    if status != "ok" or not predicted_action:
        return False, "Техническая ошибка запуска или пустое действие"

    exp_action = expected_pipeline_action(case)
    if predicted_action != exp_action:
        return False, f"Ожидалось действие '{exp_action}', получено '{predicted_action}'"

    if exp_action == "clarify":
        clean_q = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
        if not clean_q:
            return False, "Не сформированы уточняющие вопросы сотруднику"
        if diffs:
            return False, "При запросе уточнения не должны предлагаться правки статей"
        return True, "Корректно запрошено уточнение недостающих данных"

    if exp_action == "create_new":
        if not diffs:
            return False, "Не сгенерирован черновик новой статьи"
        draft = diffs[0]
        if not draft.path.endswith(".md") or "/" not in draft.path:
            return False, f"Некорректный путь новой статьи: '{draft.path}'"
        if draft.path in existing_vault_paths:
            return False, f"Путь '{draft.path}' перезаписывает существующую статью"
        if not draft.updated_markdown.lstrip().startswith("# ") or not draft.unified_diff.strip():
            return False, "Черновик новой статьи не содержит Markdown-заголовка # или пуст"
        return True, f"Создан черновик новой статьи '{draft.path}'"

    diff_by_path = {d.path: d for d in diffs if d.unified_diff.strip()}
    expected_paths = list(case.get("expected_articles", []))
    missing = [p for p in expected_paths if p not in diff_by_path]
    if missing:
        return False, f"Не подготовлен diff для эталонных статей: {missing}"
    return True, f"Подготовлен diff для всех целевых статей ({len(diff_by_path)} шт.)"


class WikiWeaverPipeline:
    """Мультиагентный пайплайн: Навигатор (tools + память) -> Редактор -> Верификатор."""

    def __init__(
        self,
        vault_dir: str | Path,
        memory_path: str | Path = "data/project_memory.md",
        api_key: str | None = None,
        max_attempts: int = 3,
        max_nav_rounds: int = 3,
        timeout_sec: float = 90.0,
    ) -> None:
        load_env_file()
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("Не задан OPENROUTER_API_KEY в окружении или .env")
        self.context_builder = WikiContextBuilder.from_vault_dir(vault_dir)
        self.vault = self.context_builder.vault
        self.max_attempts = max_attempts
        self.max_nav_rounds = max_nav_rounds
        self.timeout_sec = timeout_sec

        mem_file = Path(memory_path)
        self.project_memory = (
            mem_file.read_text(encoding="utf-8").strip() if mem_file.exists() else ""
        )
        self._article_texts: dict[str, str] = {
            path: art.raw_text for path, art in self.vault.articles.items()
        }
        self._existing_paths: set[str] = set(self._article_texts.keys())
        self._valid_stems: set[str] = {art.stem for art in self.vault.articles.values()}

        # Индекс обратных ссылок (backlinks): target_path -> [(source_path, matching_lines)]
        self._backlinks: dict[str, list[dict[str, Any]]] = {p: [] for p in self._existing_paths}
        for src_path, art in sorted(self.vault.articles.items()):
            for dst_path in art.outgoing_links:
                dst_stem = self.vault.articles[dst_path].stem.lower()
                mention_lines = [
                    ln.strip()
                    for ln in art.raw_text.splitlines()
                    if dst_stem in ln.lower() and "[[" in ln
                ]
                self._backlinks.setdefault(dst_path, []).append(
                    {
                        "from_article": src_path,
                        "from_title": art.title,
                        "mentions": mention_lines[:3],
                    }
                )

    def execute_vault_tool(self, name: str, args: dict[str, Any]) -> str:
        """Исполняет локальный read-only инструмент навигации по Obsidian vault."""
        if name == "search_vault":
            query = str(args.get("query") or "").strip()
            top_k = max(1, min(5, int(args.get("top_k") or 3)))
            pkt = self.context_builder.build_context(query, top_k=top_k, expand_links_for_top=2)
            out = {
                "confidence": pkt.confidence,
                "top_articles": pkt.top_articles,
                "linked_neighbors_1hop": pkt.linked_articles,
                "chunks": [
                    {
                        "article_path": c.article_path,
                        "section_title": c.section_title,
                        "score": c.score,
                        "snippet": c.snippet,
                        "wikilinks": list(c.wikilinks),
                    }
                    for c in pkt.chunks
                ],
            }
            return json.dumps(out, ensure_ascii=False)

        if name == "read_article":
            path = str(args.get("path") or "").strip().lstrip("/")
            if path not in self._article_texts:
                # Попробуем разрешить по stem (например, "auth-service" -> "services/auth-service.md")
                stem = Path(path).stem.lower()
                resolved = self.vault.stem_to_path.get(stem)
                if resolved:
                    path = resolved
            if path not in self._article_texts:
                return json.dumps(
                    {"error": f"Статья '{path}' не найдена", "available_articles": sorted(self._existing_paths)},
                    ensure_ascii=False,
                )
            return json.dumps(
                {"path": path, "markdown": self._article_texts[path]},
                ensure_ascii=False,
            )

        if name == "follow_wikilinks":
            path = str(args.get("path") or "").strip().lstrip("/")
            if path not in self.vault.articles:
                stem = Path(path).stem.lower()
                path = self.vault.stem_to_path.get(stem, path)
            art = self.vault.articles.get(path)
            if art is None:
                return json.dumps({"error": f"Статья '{path}' не найдена"}, ensure_ascii=False)
            outgoing = []
            for target in art.outgoing_links:
                t_art = self.vault.articles[target]
                preview = " ".join(
                    ln.strip() for ln in t_art.raw_text.splitlines()[1:5] if ln.strip()
                )[:220]
                outgoing.append(
                    {"target_path": target, "title": t_art.title, "preview": preview}
                )
            return json.dumps({"from": path, "outgoing_wikilinks": outgoing}, ensure_ascii=False)

        if name == "get_backlinks":
            path = str(args.get("path") or "").strip().lstrip("/")
            if path not in self._backlinks:
                stem = Path(path).stem.lower()
                path = self.vault.stem_to_path.get(stem, path)
            if path not in self._backlinks:
                return json.dumps({"error": f"Статья '{path}' не найдена"}, ensure_ascii=False)
            return json.dumps(
                {"target": path, "incoming_backlinks": self._backlinks[path]},
                ensure_ascii=False,
            )

        return json.dumps({"error": f"Неизвестный инструмент '{name}'"}, ensure_ascii=False)

    def _call_openrouter_raw(
        self,
        spec: ModelSpec,
        step_name: str,
        messages: list[dict[str, Any]],
        calls_log: list[LLMCallRecord],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        """Выполняет HTTP-вызов к OpenRouter с учётом ретраев, токенов, кэша и tool_calls."""
        last_error = "Неизвестная ошибка"
        for attempt in range(1, self.max_attempts + 1):
            payload: dict[str, Any] = {
                "model": spec.model_id,
                "messages": messages,
                **spec.request_params,
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            elif json_mode:
                payload["response_format"] = {"type": "json_object"}

            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                OPENROUTER_CHAT_URL,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/aith-llm-business/wikiweaver",
                    "X-Title": "WikiWeaver-Checkpoint3-MultiAgent",
                },
            )
            t0 = time.perf_counter()
            http_status: int | None = None
            raw_resp_bytes = b""
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    http_status = resp.status
                    raw_resp_bytes = resp.read()
                dt = time.perf_counter() - t0
                resp_json = json.loads(raw_resp_bytes.decode("utf-8"))
                if "error" in resp_json:
                    raise RuntimeError(f"OpenRouter error: {resp_json['error']}")

                usage = resp_json.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("completion_tokens") or 0)
                prompt_details = usage.get("prompt_tokens_details") or {}
                comp_details = usage.get("completion_tokens_details") or {}
                cached_tok = min(in_tok, int(prompt_details.get("cached_tokens") or 0))
                uncached_tok = max(0, in_tok - cached_tok)
                reasoning_tok = int(comp_details.get("reasoning_tokens") or 0)
                provider_cost = (
                    float(usage["cost"]) if usage.get("cost") is not None else None
                )
                calc_cost = compute_call_cost_usd(spec, in_tok, cached_tok, out_tok)
                provider_name = resp_json.get("provider")

                choices = resp_json.get("choices") or []
                message = choices[0].get("message") or {} if choices else {}
                tool_calls = message.get("tool_calls") or []
                content = message.get("content") or ""

                if tools and tool_calls:
                    calls_log.append(
                        LLMCallRecord(
                            step=step_name,
                            attempt=attempt,
                            status="ok",
                            http_status=http_status,
                            provider=provider_name,
                            duration_sec=round(dt, 4),
                            input_tokens=in_tok,
                            cached_input_tokens=cached_tok,
                            uncached_input_tokens=uncached_tok,
                            output_tokens=out_tok,
                            reasoning_tokens=reasoning_tok,
                            total_tokens=in_tok + out_tok,
                            cost_usd=calc_cost,
                            provider_reported_cost_usd=provider_cost,
                            tool_calls_requested=len(tool_calls),
                        )
                    )
                    return {"type": "tool_calls", "message": message, "tool_calls": tool_calls}

                parsed = extract_json_object(content)
                calls_log.append(
                    LLMCallRecord(
                        step=step_name,
                        attempt=attempt,
                        status="ok",
                        http_status=http_status,
                        provider=provider_name,
                        duration_sec=round(dt, 4),
                        input_tokens=in_tok,
                        cached_input_tokens=cached_tok,
                        uncached_input_tokens=uncached_tok,
                        output_tokens=out_tok,
                        reasoning_tokens=reasoning_tok,
                        total_tokens=in_tok + out_tok,
                        cost_usd=calc_cost,
                        provider_reported_cost_usd=provider_cost,
                        tool_calls_requested=0,
                    )
                )
                return {"type": "json", "data": parsed}

            except urllib.error.HTTPError as exc:
                dt = time.perf_counter() - t0
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    err_body = ""
                last_error = f"HTTP {exc.code}: {err_body or exc.reason}"
                calls_log.append(
                    LLMCallRecord(
                        step=step_name,
                        attempt=attempt,
                        status="error",
                        http_status=exc.code,
                        provider=None,
                        duration_sec=round(dt, 4),
                        input_tokens=0,
                        cached_input_tokens=0,
                        uncached_input_tokens=0,
                        output_tokens=0,
                        reasoning_tokens=0,
                        total_tokens=0,
                        cost_usd=0.0,
                        error=last_error,
                    )
                )
            except Exception as exc:
                dt = time.perf_counter() - t0
                in_tok = out_tok = cached_tok = uncached_tok = reasoning_tok = 0
                calc_cost = 0.0
                provider_cost = None
                provider_name = None
                if raw_resp_bytes:
                    try:
                        rj = json.loads(raw_resp_bytes.decode("utf-8"))
                        usage = rj.get("usage") or {}
                        in_tok = int(usage.get("prompt_tokens") or 0)
                        out_tok = int(usage.get("completion_tokens") or 0)
                        cached_tok = min(
                            in_tok,
                            int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                        )
                        uncached_tok = max(0, in_tok - cached_tok)
                        reasoning_tok = int(
                            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                        )
                        calc_cost = compute_call_cost_usd(spec, in_tok, cached_tok, out_tok)
                        provider_cost = (
                            float(usage["cost"]) if usage.get("cost") is not None else None
                        )
                        provider_name = rj.get("provider")
                    except Exception:
                        pass
                last_error = f"{type(exc).__name__}: {exc}"
                calls_log.append(
                    LLMCallRecord(
                        step=step_name,
                        attempt=attempt,
                        status="error",
                        http_status=http_status,
                        provider=provider_name,
                        duration_sec=round(dt, 4),
                        input_tokens=in_tok,
                        cached_input_tokens=cached_tok,
                        uncached_input_tokens=uncached_tok,
                        output_tokens=out_tok,
                        reasoning_tokens=reasoning_tok,
                        total_tokens=in_tok + out_tok,
                        cost_usd=calc_cost,
                        provider_reported_cost_usd=provider_cost,
                        error=last_error,
                    )
                )

            if attempt < self.max_attempts:
                time.sleep(1.0 * attempt)

        raise RuntimeError(f"Шаг '{step_name}' завершился ошибкой после {self.max_attempts} попыток: {last_error}")

    def _run_navigator(
        self,
        spec: ModelSpec,
        raw_note: str,
        calls_log: list[LLMCallRecord],
        tool_trace: list[ToolStepRecord],
    ) -> tuple[dict[str, Any], float]:
        """Агент 1 (Навигатор): исследует vault через tools и формирует план + список фактов."""
        system_prompt = (
            "Ты — Агент-Навигатор WikiWeaver. У тебя есть паспорт проекта (память) и инструменты навигации по Obsidian vault: "
            "`search_vault`, `read_article`, `follow_wikilinks`, `get_backlinks`.\n\n"
            f"=== ПАСПОРТ ПРОЕКТА (PROJECT MEMORY) ===\n{self.project_memory}\n========================================\n\n"
            "Правила работы:\n"
            "1. Если в заметке НЕТ конкретных фактов, названия сервиса, метрик или сути изменений "
            "(например, эмоциональная жалоба «вчера всё сломалось, обновите доки»), НЕ вызывай инструменты, а сразу верни JSON с `action = \"clarify\"` и 2-3 вопросами.\n"
            "2. Иначе обязательно используй инструменты (за 1-3 шага): найди релевантные статьи через `search_vault`, "
            "проверь связанные статьи и обратные ссылки (`follow_wikilinks` / `get_backlinks`) и прочитай целевые статьи (`read_article`), "
            "чтобы не пропустить смежные статьи (например, сервис + его техдолг в `tech-debt/` или пайплайн заказа + сервис уведомлений).\n"
            "3. Если в заметке описан новый сервис, внешняя интеграция (например, курьерская служба), ML-модель или юридический регламент (например, GDPR), "
            "которого нет в существующих статьях vault, выбери `action = \"create_new\"` и предложи путь `<folder>/<slug>.md`.\n"
            "4. Выпиши в `extracted_facts` ТОЛЬКО те конкретные факты, которые явно сообщил сотрудник (без домыслов).\n"
            "5. Поставь `update_project_memory = true`, если создаётся новая статья (`create_new`) или закрывается задача из `tech-debt/`.\n\n"
            "Когда закончишь навигацию, верни СТРОГО JSON-объект:\n"
            "{\n"
            "  \"action\": \"update\" | \"create_new\" | \"clarify\",\n"
            "  \"target_articles\": [\"path/to/existing.md\"],\n"
            "  \"new_article_path\": \"folder/new-slug.md\" | null,\n"
            "  \"extracted_facts\": [\"Факт 1 из заметки\", \"Факт 2\"],\n"
            "  \"update_project_memory\": true | false,\n"
            "  \"plan\": \"Краткий план правок\",\n"
            "  \"questions\": [\"Вопрос 1 (только для clarify)\"]\n"
            "}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"СЫРАЯ ЗАМЕТКА СОТРУДНИКА:\n{raw_note}"},
        ]
        tool_dt = 0.0

        for round_idx in range(1, self.max_nav_rounds + 1):
            res = self._call_openrouter_raw(
                spec=spec,
                step_name=f"navigator_r{round_idx}",
                messages=messages,
                calls_log=calls_log,
                tools=NAVIGATOR_TOOLS,
                json_mode=False,
            )
            if res["type"] == "json":
                return res["data"], tool_dt

            assistant_msg = res["message"]
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                    "tool_calls": assistant_msg["tool_calls"],
                }
            )
            for tc in assistant_msg["tool_calls"]:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                t_t0 = time.perf_counter()
                tool_output = self.execute_vault_tool(fn_name, parsed_args)
                tool_dt += time.perf_counter() - t_t0

                tool_trace.append(
                    ToolStepRecord(
                        tool=fn_name,
                        args=parsed_args,
                        result_preview=tool_output[:240],
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{round_idx}"),
                        "name": fn_name,
                        "content": tool_output,
                    }
                )

        # Лимит шагов навигации исчерпан — запрашиваем финальный JSON-план без tools
        messages.append(
            {
                "role": "user",
                "content": "Лимит шагов навигации достигнут. На основе собранных данных верни финальный JSON-объект плана.",
            }
        )
        final_res = self._call_openrouter_raw(
            spec=spec,
            step_name="navigator_finalize",
            messages=messages,
            calls_log=calls_log,
            tools=None,
            json_mode=True,
        )
        return final_res["data"], tool_dt

    def _run_editor(
        self,
        spec: ModelSpec,
        step_name: str,
        raw_note: str,
        action: str,
        plan: str,
        extracted_facts: list[str],
        target_paths: list[str],
        update_memory: bool,
        calls_log: list[LLMCallRecord],
        previous_drafts: list[ArticleDiff] | None = None,
        verifier_issues: list[str] | None = None,
    ) -> dict[str, Any]:
        """Агент 2 (Редактор): пишет обновлённый Markdown статей (и патч памяти) или исправляет замечания Верификатора."""
        stems_list = sorted(self._valid_stems)
        if action == "create_new" and target_paths:
            stems_list = sorted({*stems_list, Path(target_paths[0]).stem})
        stems_str = ", ".join(f"[[{s}]]" for s in stems_list)
        facts_block = "\n".join(f"- {f}" for f in extracted_facts) if extracted_facts else f"- {raw_note}"

        if action == "update":
            originals = "\n\n".join(
                f"=== {p} ===\n{self._article_texts[p].strip()}"
                for p in target_paths
                if p in self._article_texts
            )
            task_block = (
                f"Обнови существующие статьи: {target_paths}.\n"
                "Верни ПОЛНЫЙ обновлённый Markdown каждой статьи. Сохрани структуру `#` и `##`, не удаляй соседние разделы "
                "и существующие `[[wikilinks]]`, внеси ТОЛЬКО подтверждённые факты.\n\n"
                f"ИСХОДНЫЙ ТЕКСТ СТАТЕЙ:\n{originals}"
            )
        else:
            new_path = target_paths[0]
            task_block = (
                f"Создай новую статью по пути `{new_path}`.\n"
                "Оформи в стиле проектной wiki: заголовок `# Название`, 2-3 лаконичных раздела `## ...` (или таблица параметров) "
                "СТРОГО по фактам из заметки. Не придумывай интеграции с другими сервисами, сроки или процедуры, которых нет в заметке! "
                "Ссылки `[[wikilinks]]` ставь только из списка допустимых и только как нейтральное «См. также», если связь уместна."
            )

        memory_instruction = (
            "Также верни в `updated_project_memory` полный обновлённый текст паспорта проекта, добавив 1 строку про новую статью "
            "или обновив статус закрытого техдолга."
            if update_memory
            else "Паспорт проекта менять не нужно: верни `\"updated_project_memory\": null`."
        )

        revision_block = ""
        if previous_drafts and verifier_issues:
            prev_text = "\n\n".join(f"=== {d.path} ===\n{d.updated_markdown}" for d in previous_drafts)
            issues_text = "\n".join(f"- {iss}" for iss in verifier_issues)
            revision_block = (
                "\n\nВНИМАНИЕ — ЗАМЕЧАНИЯ ВЕРИФИКАТОРА К ТВОЕМУ ЧЕРНОВИКУ (исправь все пункты, удали любые додуманные утверждения и битые ссылки):\n"
                f"{issues_text}\n\nТВОЙ ПРЕДЫДУЩИЙ ЧЕРНОВИК:\n{prev_text}"
            )

        system_prompt = (
            "Ты — Агент-Редактор WikiWeaver. Готовишь точный Markdown для ревью человеком.\n\n"
            f"=== ПАСПОРТ ПРОЕКТА (PROJECT MEMORY) ===\n{self.project_memory}\n========================================\n\n"
            f"Допустимые `[[wikilinks]]` в vault: {stems_str}.\n"
            "ЗАПРЕЩЕНО придумывать факты, метрики, сервисы или процедуры, которых нет в подтверждённых фактах или исходном тексте статьи.\n"
            f"{memory_instruction}\n"
            "Верни СТРОГО JSON-объект:\n"
            "{\n"
            "  \"summary\": \"Краткое резюме правок для сотрудника (1-2 предложения)\",\n"
            "  \"articles\": [\n"
            "    {\"path\": \"folder/article.md\", \"updated_markdown\": \"# Заголовок\\n\\n## Раздел\\n...\"}\n"
            "  ],\n"
            "  \"updated_project_memory\": \"полный обновлённый Markdown паспорта\" | null\n"
            "}"
        )
        user_prompt = (
            f"СЫРАЯ ЗАМЕТКА СОТРУДНИКА:\n{raw_note}\n\n"
            f"ПОДТВЕРЖДЁННЫЕ ФАКТЫ:\n{facts_block}\n\n"
            f"ПЛАН НАВИГАТОРА:\n{plan}\n\n"
            f"ЗАДАНИЕ:\n{task_block}{revision_block}"
        )
        res = self._call_openrouter_raw(
            spec=spec,
            step_name=step_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            calls_log=calls_log,
            tools=None,
            json_mode=True,
        )
        return res["data"]

    def _run_verifier(
        self,
        spec: ModelSpec,
        raw_note: str,
        action: str,
        extracted_facts: list[str],
        diffs: list[ArticleDiff],
        calls_log: list[LLMCallRecord],
    ) -> dict[str, Any]:
        """Агент 3 (Верификатор): независимый критик, проверяющий unified diff по 3 жёстким правилам."""
        allowed_stems = set(self._valid_stems)
        for d in diffs:
            if d.is_new:
                allowed_stems.add(Path(d.path).stem)

        # Дополнительно кодом находим любые битые [[wikilinks]] в новом тексте для точной подсказки критику
        broken_links: list[str] = []
        for d in diffs:
            for raw_link in WIKILINK_RE.findall(d.updated_markdown):
                stem = Path(raw_link.strip()).stem
                if stem not in allowed_stems and stem.lower() not in {s.lower() for s in allowed_stems}:
                    broken_links.append(f"{d.path}: [[{raw_link}]]")

        originals_block = "\n\n".join(
            f"=== ИСХОДНИК {d.path} ===\n"
            + ("(новая статья)" if d.is_new else self._article_texts.get(d.path, "").strip())
            for d in diffs
        )
        diffs_block = "\n\n".join(f"=== DIFF {d.path} ===\n{d.unified_diff.strip()}" for d in diffs)
        facts_block = "\n".join(f"- {f}" for f in extracted_facts) if extracted_facts else f"- {raw_note}"

        system_prompt = (
            "Ты — независимый Агент-Верификатор WikiWeaver. Проверь предложенный `unified diff` перед показом сотруднику.\n"
            "Проверяй СТРОГО 3 правила (не придирайся к стилю и формулировкам, если факты верны):\n"
            "1. ОТСУТСТВИЕ ВЫДУМАННЫХ ФАКТОВ: содержат ли добавленные строки (`+`) утверждения о новых технических механизмах, "
            "метриках, сроках или действиях других сервисов, которых НЕТ ни в сырой заметке сотрудника, ни в исходном тексте статьи? "
            "(Нейтральная справочная ссылка вида «См. также [[...]]» допустима, а выдуманная интеграция с чужим сервисом — ошибка).\n"
            "2. ПОЛНОТА И СОХРАННОСТЬ: отражены ли ключевые факты из заметки во всех поданных статьях и не удалены ли случайно "
            "несвязанные разделы существующей статьи?\n"
            "3. ВАЛИДНОСТЬ ССЫЛОК И СТРУКТУРЫ: есть ли заголовок `# `, разделы `## ` и нет ли битых `[[wikilinks]]`?\n\n"
            "Если все 3 правила выполнены, верни `\"verdict\": \"pass\"` и пустой список `\"issues\": []`.\n"
            "Если есть реальное нарушение хотя бы одного правила, верни `\"verdict\": \"revise\"` и конкретный список строк для исправления.\n"
            "Верни СТРОГО JSON-объект:\n"
            "{\n"
            "  \"verdict\": \"pass\" | \"revise\",\n"
            "  \"issues\": [\"Конкретное замечание 1\"]\n"
            "}"
        )
        user_prompt = (
            f"СЫРАЯ ЗАМЕТКА СОТРУДНИКА:\n{raw_note}\n\n"
            f"ПОДТВЕРЖДЁННЫЕ ФАКТЫ:\n{facts_block}\n\n"
            f"ТИП ДЕЙСТВИЯ: {action}\n"
            f"АВТОПРОВЕРКА БИТЫХ [[wikilinks]]: {broken_links if broken_links else 'битых ссылок нет'}\n\n"
            f"{originals_block}\n\n"
            f"{diffs_block}"
        )
        res = self._call_openrouter_raw(
            spec=spec,
            step_name="verifier",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            calls_log=calls_log,
            tools=None,
            json_mode=True,
        )
        return res["data"]

    def _parse_editor_diffs(
        self,
        editor_out: dict[str, Any],
        action: str,
        fallback_new_path: str | None,
    ) -> tuple[str, list[ArticleDiff], str]:
        summary = str(editor_out.get("summary") or "").strip()
        diffs: list[ArticleDiff] = []
        articles_out = editor_out.get("articles") or []

        if action == "create_new":
            if articles_out and isinstance(articles_out[0], dict):
                md_text = str(articles_out[0].get("updated_markdown") or "").strip()
                out_path = str(articles_out[0].get("path") or fallback_new_path or "services/new-article.md").strip().lstrip("/")
                if md_text:
                    diffs.append(
                        ArticleDiff(
                            path=out_path,
                            is_new=True,
                            updated_markdown=md_text,
                            unified_diff=build_unified_diff(out_path, None, md_text),
                        )
                    )
        else:
            for item in articles_out:
                if not isinstance(item, dict):
                    continue
                out_path = str(item.get("path") or "").strip().lstrip("/")
                if out_path not in self._existing_paths:
                    resolved = self.vault.stem_to_path.get(Path(out_path).stem.lower())
                    if resolved:
                        out_path = resolved
                md_text = str(item.get("updated_markdown") or "").strip()
                if out_path in self._existing_paths and md_text:
                    diffs.append(
                        ArticleDiff(
                            path=out_path,
                            is_new=False,
                            updated_markdown=md_text,
                            unified_diff=build_unified_diff(
                                out_path, self._article_texts[out_path], md_text
                            ),
                        )
                    )

        mem_diff = ""
        updated_mem = editor_out.get("updated_project_memory")
        if isinstance(updated_mem, str) and updated_mem.strip() and self.project_memory:
            mem_diff = build_unified_diff("data/project_memory.md", self.project_memory, updated_mem.strip())
        return summary, diffs, mem_diff

    def run_case(self, case: dict[str, Any], model_id: str) -> PipelineRunRecord:
        """Выполняет один сквозной запуск 3-агентного пайплайна по запросу пользователя."""
        if model_id not in MODEL_SPECS:
            raise KeyError(f"Неизвестная модель: {model_id}")
        spec = MODEL_SPECS[model_id]

        t_start = time.perf_counter()
        calls_log: list[LLMCallRecord] = []
        tool_trace: list[ToolStepRecord] = []
        predicted_action: str | None = None
        target_articles: list[str] = []
        extracted_facts: list[str] = []
        questions: list[str] = []
        diffs: list[ArticleDiff] = []
        memory_diff = ""
        summary = ""
        verifier_verdict: str | None = None
        verifier_issues: list[str] = []
        revision_applied = False
        error_msg: str | None = None
        status = "ok"
        tool_dt = 0.0

        try:
            nav_plan, tool_dt = self._run_navigator(spec, case["raw_note"], calls_log, tool_trace)
            raw_action = str(nav_plan.get("action") or "").strip().lower()
            if raw_action not in {"update", "create_new", "clarify"}:
                raise ValueError(f"Недопустимое значение action='{raw_action}' от Навигатора")
            predicted_action = raw_action
            plan = str(nav_plan.get("plan") or "").strip()
            raw_facts = nav_plan.get("extracted_facts") or []
            extracted_facts = [str(f).strip() for f in raw_facts if str(f).strip()]
            update_mem = bool(nav_plan.get("update_project_memory"))

            if predicted_action == "clarify":
                raw_qs = nav_plan.get("questions") or []
                questions = [str(q).strip() for q in raw_qs if str(q).strip()]
                summary = plan or "Запрошено уточнение недостающих сведений у сотрудника."
            else:
                fallback_new_path: str | None = None
                if predicted_action == "create_new":
                    new_path = str(nav_plan.get("new_article_path") or "").strip().lstrip("/")
                    if not new_path:
                        raw_t = nav_plan.get("target_articles") or []
                        new_path = str(raw_t[0]).strip().lstrip("/") if raw_t else "services/new-article.md"
                    if not new_path.endswith(".md"):
                        new_path = f"{new_path}.md"
                    if "/" not in new_path:
                        new_path = f"services/{new_path}"
                    target_articles = [new_path]
                    fallback_new_path = new_path
                    update_mem = True
                else:
                    raw_targets = nav_plan.get("target_articles") or []
                    valid_targets: list[str] = []
                    for p in raw_targets:
                        norm_p = str(p).strip().lstrip("/")
                        if norm_p not in self._existing_paths:
                            resolved = self.vault.stem_to_path.get(Path(norm_p).stem.lower())
                            if resolved:
                                norm_p = resolved
                        if norm_p in self._existing_paths and norm_p not in valid_targets:
                            valid_targets.append(norm_p)
                    if not valid_targets:
                        pkt = self.context_builder.build_context(case["raw_note"], top_k=1)
                        valid_targets = [p for p in pkt.top_articles if p in self._existing_paths]
                    target_articles = valid_targets

                editor_out = self._run_editor(
                    spec=spec,
                    step_name="editor",
                    raw_note=case["raw_note"],
                    action=predicted_action,
                    plan=plan,
                    extracted_facts=extracted_facts,
                    target_paths=target_articles,
                    update_memory=update_mem,
                    calls_log=calls_log,
                )
                summary, diffs, memory_diff = self._parse_editor_diffs(
                    editor_out, predicted_action, fallback_new_path
                )

                if diffs:
                    ver_out = self._run_verifier(
                        spec=spec,
                        raw_note=case["raw_note"],
                        action=predicted_action,
                        extracted_facts=extracted_facts,
                        diffs=diffs,
                        calls_log=calls_log,
                    )
                    raw_verdict = str(ver_out.get("verdict") or "pass").strip().lower()
                    verifier_verdict = "revise" if raw_verdict == "revise" else "pass"
                    verifier_issues = [
                        str(iss).strip()
                        for iss in (ver_out.get("issues") or [])
                        if str(iss).strip()
                    ]

                    if verifier_verdict == "revise" and verifier_issues:
                        rev_out = self._run_editor(
                            spec=spec,
                            step_name="editor_revision",
                            raw_note=case["raw_note"],
                            action=predicted_action,
                            plan=plan,
                            extracted_facts=extracted_facts,
                            target_paths=target_articles,
                            update_memory=update_mem,
                            calls_log=calls_log,
                            previous_drafts=diffs,
                            verifier_issues=verifier_issues,
                        )
                        rev_summary, rev_diffs, rev_mem_diff = self._parse_editor_diffs(
                            rev_out, predicted_action, fallback_new_path
                        )
                        if rev_diffs:
                            diffs = rev_diffs
                            summary = rev_summary or summary
                            memory_diff = rev_mem_diff or memory_diff
                            revision_applied = True

        except Exception as exc:
            status = "error"
            error_msg = str(exc)

        total_dt = time.perf_counter() - t_start
        solved, solved_reason = evaluate_solved(
            case=case,
            status=status,
            predicted_action=predicted_action,
            diffs=diffs,
            questions=questions,
            existing_vault_paths=self._existing_paths,
        )

        in_sum = sum(c.input_tokens for c in calls_log)
        cached_sum = sum(c.cached_input_tokens for c in calls_log)
        uncached_sum = sum(c.uncached_input_tokens for c in calls_log)
        out_sum = sum(c.output_tokens for c in calls_log)
        reas_sum = sum(c.reasoning_tokens for c in calls_log)
        cost_sum = round(sum(c.cost_usd for c in calls_log), 8)
        prov_cost_sum = round(
            sum((c.provider_reported_cost_usd or 0.0) for c in calls_log), 8
        )
        retries_count = sum(1 for c in calls_log if c.attempt > 1)

        return PipelineRunRecord(
            case_id=case["id"],
            category=case["category"],
            model=model_id,
            status=status,
            expected_action=expected_pipeline_action(case),
            predicted_action=predicted_action,
            expected_articles=list(case.get("expected_articles", [])),
            target_articles=target_articles,
            solved=solved,
            solved_reason=solved_reason,
            duration_sec=round(total_dt, 4),
            tool_exec_duration_sec=round(tool_dt, 6),
            num_calls=len(calls_log),
            num_retries=retries_count,
            num_tool_calls=len(tool_trace),
            verifier_verdict=verifier_verdict,
            verifier_issues=verifier_issues,
            revision_applied=revision_applied,
            input_tokens=in_sum,
            cached_input_tokens=cached_sum,
            uncached_input_tokens=uncached_sum,
            output_tokens=out_sum,
            reasoning_tokens=reas_sum,
            total_tokens=in_sum + out_sum,
            cost_usd=cost_sum,
            provider_reported_cost_usd=prov_cost_sum,
            summary=summary,
            extracted_facts=extracted_facts,
            questions=questions,
            diffs=diffs,
            memory_diff=memory_diff,
            tool_trace=tool_trace,
            calls=calls_log,
            error=error_msg,
        )
