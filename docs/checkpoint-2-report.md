# Чекпоинт №2 — Сборка контекста для LLM (WikiWeaver)

## 1. Задача и принцип работы компонента

В проекте **WikiWeaver** участник IT-команды передаёт «сырой» текст обновления (описание фичи, пайплайна, техдолга или изменения в регламенте). Прежде чем LLM сможет предложить diff для Obsidian vault, ей нужен точный контекст: какие статьи и разделы затронуты, какие смежные статьи связаны с ними через `[[wikilinks]]`, а в каких случаях подходящей статьи ещё нет и нужно создать новую.

Компонент реализован в [`src/context_builder/`](../src/context_builder/):

1. **Парсер Obsidian vault (`vault.py`):**
   - Рекурсивно читает все `.md`-файлы, извлекает каталог, заголовок статьи (`#`), разбивает статьи на смысловые чанки по разделам (`##`).
   - В каждый чанк добавляется контекстный префикс (`Каталог`, `Статья`, `Раздел`) — это предотвращает потерю смысла коротких разделов.
   - Извлекает все `[[wikilinks]]` и строит ненаправленный 1-hop граф связей между статьями.
2. **Гибридный поиск (`retriever.py`):**
   - **Okapi BM25 по словам** (вес `0.50`) — хорошо ловит точные технические сущности (`ClickHouse`, `Airflow`, `Kong`, `429`, `Idempotency-Key`, `order_events`, `P95`).
   - **Косинусная близость TF-IDF по символьным n-граммам (3–5)** (вес `0.50`) — устойчива к русским падежам, словоформам и составным терминам без тяжёлых внешних зависимостей.
   - **Порог уверенности (`min_score_threshold = 0.30`):** если лучший гибридный скор ниже порога, компонент возвращает `action_hint = "create_new"` и дерево каталогов vault вместо нерелевантных фрагментов.
   - **Расширение по графу `[[wikilinks]]`:** для первых двух найденных статей подтягиваются 1-hop связанные статьи (`linked_articles`), чтобы при обновлении техдолга или сервиса агент видел смежные документы и не ломал перекрёстные ссылки.

### Контракт входа и выхода

- **Вход:** `raw_note: str` (сырой текст от разработчика/ПМ), `top_k: int = 3`.
- **Выход (`ContextPacket`, JSON):**
  - `action_hint`: `"update"` или `"create_new"`;
  - `confidence`: итоговый гибридный скор лучшего совпадения;
  - `top_articles`: список путей до top-K релевантных статей;
  - `linked_articles`: 1-hop связанные статьи из графа `[[wikilinks]]`;
  - `chunks`: фрагменты разделов с `chunk_id`, `article_path`, `section_title`, `score`, `bm25_score`, `tfidf_score`, `snippet`, `wikilinks`;
  - `vault_structure`: дерево каталогов и заголовков vault (для выбора места новой статьи).

---

## 2. Источники данных и тестовый набор

- **Тестовый Obsidian vault ([`data/sample_vault/`](../data/sample_vault/)):** 16 взаимосвязанных Markdown-статей типовой IT-платформы (`OrderFlow`) в 5 каталогах: `architecture/` (3), `services/` (4), `pipelines/` (3), `tech-debt/` (3), `onboarding/` (3). Статьи содержат таблицы, технические параметры и перекрёстные `[[wikilinks]]`.
- **Тестовый набор ([`data/golden_set.json`](../data/golden_set.json)):** 20 кейсов с проверяемыми эталонами (`expected_articles`, `expected_action`, `pass_condition`):
  - **8 типичных (`typical`, T01–T08):** прямые обновления фич, пайплайнов, мониторинга и онбординга.
  - **7 сложных (`hard`, H01–H07):** разговорные перефразировки и синонимы без совпадения слов заголовка (`H05`, `H06`), обновление сразу двух связанных статей (`H01`–`H04`), запрос на английском языке по русскоязычной wiki (`H07`).
  - **5 пограничных (`edge`, E01–E05):** 3 темы, которых нет в vault (`E01` СДЭК, `E02` GDPR, `E03` ML-антифрод → ожидается `create_new`), 1 кейс на снятие явно указанного ограничения в существующей статье (`E04` push-уведомления iOS/Android → `update`), 1 слишком размытый запрос без сущностей (`E05` → `create_new`).

---

## 3. Выбор и обоснование метрик

| Метрика | Формула / смысл | Почему важна для WikiWeaver |
|---|---|---|
| **Recall@3** и **Recall (top-3 + wikilinks)** *(основная)* | Доля эталонных статей, попавших в top-3 и в итоговый контекст с учётом 1-hop `[[wikilinks]]` | Если пропустить связанную статью (например, обновить техдолг и забыть статью сервиса), wiki начнёт противоречить сама себе и плодить дубликаты. |
| **Hit Rate@3** | Доля `update`-кейсов, где хотя бы одна эталонная статья попала в top-3 | Показывает базовую способность поиска выходить на правильную область wiki. |
| **MRR** | Средний обратный ранг первой правильной статьи в top-3 | Чем выше целевая статья в контексте, тем точнее LLM сфокусируется на нужном разделе при генерации diff. |
| **No-Match Accuracy** | Доля `create_new`-кейсов, где компонент корректно вернул `action_hint = "create_new"` | Защищает от ложного редактирования чужих статей, когда разработчик приносит принципиально новую тему или слишком общий текст. |

---

## 4. Результаты замеров

Замер выполнен командой `python3 -m src.eval.run_eval` (`top_k = 3`, `threshold = 0.30`). Полный JSON-вывод сохранён в [`results/eval_results.json`](../results/eval_results.json).

### Сводная таблица

| Метрика | Значение | Комментарий |
|---|---:|---|
| **Hit Rate@3** | **100.00%** (16/16) | Во всех `update`-кейсах нужная статья есть в top-3 |
| **Recall@3** (без графа ссылок) | **90.62%** | На 3 мульти-статейных кейсах (`H02`, `H03`, `H04`) в top-3 попала 1 из 2 статей |
| **Recall (top-3 + `[[wikilinks]]`)** | **100.00%** | Граф связей Obsidian добрал вторую связанную статью во всех 3 случаях (+9.38 п.п.) |
| **MRR** | **0.9375** | В 14 из 16 `update`-кейсов эталон на 1-м месте, в 2 (`T06`, `H05`) — на 2-м |
| **No-Match Accuracy** | **75.00%** (3/4) | `E01`, `E03`, `E05` распознаны верно; `E02` — ложное срабатывание |
| **Overall Pass Rate** | **95.00%** (19/20) | `typical`: 8/8, `hard`: 7/7, `edge`: 4/5 |

### Фактические результаты по примерам

| ID | Категория | Ожидание | Факт (`action`, `conf`) | Top-3 статьи | Итог |
|---|---|---|---|---|---|
| T01 | typical | `update` · `auth-service.md` | `update` (`0.6868`) | `auth-service.md`, `system-overview.md`, `catalog-service.md` | PASS |
| T02 | typical | `update` · `billing-service.md` | `update` (`0.6637`) | `billing-service.md` | PASS |
| T03 | typical | `update` · `etl-analytics.md` | `update` (`0.6474`) | `etl-analytics.md`, `data-storage.md`, `monitoring-alerts.md` | PASS |
| T04 | typical | `update` · `ci-cd-deploy.md` | `update` (`0.6242`) | `ci-cd-deploy.md`, `onboarding-checklist.md`, `db-sharding-debt.md` | PASS |
| T05 | typical | `update` · `catalog-service.md` | `update` (`0.6370`) | `catalog-service.md`, `data-storage.md`, `order-pipeline.md` | PASS |
| T06 | typical | `update` · `notification-service.md` | `update` (`0.4736`) | `billing-service.md`, `notification-service.md`, `retry-policy-debt.md` | PASS *(rank 2)* |
| T07 | typical | `update` · `monitoring-alerts.md` | `update` (`0.6521`) | `monitoring-alerts.md` | PASS |
| T08 | typical | `update` · `onboarding-checklist.md` | `update` (`0.4209`) | `onboarding-checklist.md`, `data-storage.md`, `ci-cd-deploy.md` | PASS |
| H01 | hard | `update` · `api-gateway.md`, `rate-limit-debt.md` | `update` (`0.4258`) | `rate-limit-debt.md`, `api-gateway.md`, `db-sharding-debt.md` | PASS |
| H02 | hard | `update` · `retry-policy-debt.md`, `billing-service.md` | `update` (`0.4980`) | `retry-policy-debt.md`, `data-storage.md`, `notification-service.md` *(+ `billing-service.md` из links)* | PASS |
| H03 | hard | `update` · `db-sharding-debt.md`, `data-storage.md` | `update` (`0.4325`) | `db-sharding-debt.md`, `order-pipeline.md`, `etl-analytics.md` *(+ `data-storage.md` из links)* | PASS |
| H04 | hard | `update` · `order-pipeline.md`, `notification-service.md` | `update` (`0.4256`) | `notification-service.md`, `billing-service.md` *(+ `order-pipeline.md` из links)* | PASS |
| H05 | hard | `update` · `incident-runbook.md` | `update` (`0.4538`) | `monitoring-alerts.md`, `incident-runbook.md`, `billing-service.md` | PASS *(rank 2)* |
| H06 | hard | `update` · `data-storage.md` | `update` (`0.5021`) | `data-storage.md`, `catalog-service.md`, `auth-service.md` | PASS |
| H07 | hard | `update` · `etl-analytics.md` | `update` (`0.5006`) | `etl-analytics.md`, `data-storage.md` | PASS |
| E01 | edge | `create_new` (СДЭК) | `create_new` (`0.0427`) | `[]` | PASS |
| **E02** | **edge** | **`create_new` (GDPR / удаление ПДн)** | **`update` (`0.4222`)** | **`incident-runbook.md`, `data-storage.md`, `rate-limit-debt.md`** | **FAIL** |
| E03 | edge | `create_new` (ML-антифрод CatBoost) | `create_new` (`0.2719`) | `[]` | PASS |
| E04 | edge | `update` · `notification-service.md` | `update` (`0.5982`) | `notification-service.md`, `api-gateway.md`, `incident-runbook.md` | PASS |
| E05 | edge | `create_new` (размытый текст про баг) | `create_new` (`0.0382`) | `[]` | PASS |

---

## 5. Разбор ошибок и выводы

1. **Ошибка `E02` (ложное срабатывание `update` вместо `create_new`, `conf = 0.4222`):**
   - **Причина:** в запросе про GDPR встречаются общие слова *«регламент»*, *«данных»*, *«30 дней»*, которые совпадают с лексикой статей `incident-runbook.md` (*«Регламент...»*) и `data-storage.md` (*«Хранилища данных... с хранением 30 дней»*). Лексический поиск (BM25 + char n-gram TF-IDF) не понимает, что предметная область «юридическое удаление ПДн по GDPR» отсутствует в базе.
   - **Как исправлять дальше:** добавить на следующем этапе плотные семантические эмбеддинги + кросс-энкодер / короткий relevance-check через LLM перед решением `update` vs `create_new`.
2. **Снижение ранга в `T06` и `H05` (`MRR = 0.9375`):**
   - В `T06` слово *«транзакционных»* и *«retry-очереди»* вывели `billing-service.md` на 1-е место выше `notification-service.md` (2-е место).
   - В `H05` разговорная формулировка *«ночных аварий»* без слова *«инцидент»* подняла `monitoring-alerts.md` выше `incident-runbook.md`.
   - В обоих случаях нужная статья попала в top-2, но для точного выбора главной статьи поможет семантический реранкинг.
3. **Эффект графа `[[wikilinks]]` (`H02`, `H03`, `H04`):**
   - В трёх сложных кейсах обновление затрагивало и статью техдолга/пайплайна, и статью связанного сервиса. Чистый top-3 находил только одну из двух статей (`Recall@3 = 90.62%`), а 1-hop расширение по `[[wikilinks]]` подняло полноту контекста до **100%**. Для Obsidian-based wiki использование графа ссылок даёт измеримый выигрыш.

---

## 6. Как повторить проверку

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m src.eval.run_eval
```

Ручная проверка на произвольной заметке:

```bash
python3 -m src.context_builder.cli "Заменили Postmark на Resend в сервисе уведомлений"
```
