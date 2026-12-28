# Паспорт проекта OrderFlow (память WikiWeaver)

## 1. О системе
OrderFlow — e-commerce бэкенд-платформа обработки заказов, платежей и аналитики. Сервисы общаются через API Gateway (NGINX + Kong) и RabbitMQ.

## 2. Каноническая терминология
- Авторизация: `auth-service` (JWT RS256: access/refresh токены, RBAC роли).
- Платежи: `billing-service` (Stripe, ЮKassa, заголовок `Idempotency-Key`, вебхуки).
- Каталог и склад: `catalog-service` (Elasticsearch, резерв остатков `POST /inventory/reserve`, кэш в Redis).
- Уведомления: `notification-service` (email, Telegram-бот, Jinja2 шаблоны, retry-очередь).
- Хранилища: PostgreSQL 16 (`pgBackRest` бэкапы в S3), Redis, ClickHouse (аналитические витрины в Superset).
- Инфраструктура: GitHub Actions, GHCR, canary rollout, Prometheus, Grafana, Loki, PagerDuty, WireGuard VPN.

## 3. Карта разделов Obsidian Vault
- `architecture/` — общая схема (`system-overview.md`), шлюз (`api-gateway.md`), БД и кэш (`data-storage.md`).
- `services/` — карточки микросервисов (`auth-service.md`, `billing-service.md`, `catalog-service.md`, `notification-service.md`).
- `pipelines/` — жизненный цикл заказа (`order-pipeline.md`), ночной ETL (`etl-analytics.md`), деплой (`ci-cd-deploy.md`).
- `tech-debt/` — открытые и закрытые задачи техдолга:
  - `rate-limit-debt.md` — статус: открыт (429 на мобильном клиенте из-за sliding window в `api-gateway`).
  - `retry-policy-debt.md` — статус: открыт (синхронные ретраи вебхуков в `billing-service`, план на DLQ и алерт в `monitoring-alerts`).
  - `db-sharding-debt.md` — статус: открыт (рост таблицы `order_events` в `data-storage` до 1.8 ТБ, план на месячные партиции и S3).
- `onboarding/` — чеклист новичка (`onboarding-checklist.md`), мониторинг и SLO (`monitoring-alerts.md`), инциденты (`incident-runbook.md`).
- Новые домены (например, внешняя логистика, ML-антифрод, юридические регламенты/комплаенс) создаются отдельной статьёй в подходящем по смыслу каталоге (`services/`, `onboarding/` или новом профильном каталоге).
