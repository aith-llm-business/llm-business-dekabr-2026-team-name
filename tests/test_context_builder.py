"""Юнит-тесты для парсера Obsidian vault и сборщика контекста WikiWeaver."""

from pathlib import Path

from src.context_builder import ObsidianVault, WikiContextBuilder

VAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_vault"


def test_vault_loads_articles_and_wikilinks() -> None:
    vault = ObsidianVault.load(VAULT_DIR)
    assert len(vault.articles) == 16
    assert "services/billing-service.md" in vault.articles
    billing_links = vault.neighbors("services/billing-service.md")
    assert "tech-debt/retry-policy-debt.md" in billing_links
    assert "pipelines/order-pipeline.md" in billing_links


def test_typical_update_finds_target_article() -> None:
    builder = WikiContextBuilder.from_vault_dir(VAULT_DIR)
    packet = builder.build_context(
        "Добавили новую роль auditor в RBAC и сократили TTL access-токена в auth-service.",
        top_k=3,
    )
    assert packet.action_hint == "update"
    assert packet.top_articles[0] == "services/auth-service.md"
    assert len(packet.chunks) >= 1


def test_wikilink_expansion_pulls_related_article() -> None:
    builder = WikiContextBuilder.from_vault_dir(VAULT_DIR)
    packet = builder.build_context(
        "Заменили sliding window в Kong на token bucket, чтобы мобильное приложение не получало 429.",
        top_k=3,
    )
    assert packet.action_hint == "update"
    all_articles = set(packet.all_context_articles)
    assert "architecture/api-gateway.md" in all_articles
    assert "tech-debt/rate-limit-debt.md" in all_articles


def test_unknown_topic_triggers_create_new() -> None:
    builder = WikiContextBuilder.from_vault_dir(VAULT_DIR)
    packet = builder.build_context(
        "Запустили интеграцию с курьерской службой СДЭК: расчёт тарифа по весу посылки и печать штрихкода.",
        top_k=3,
    )
    assert packet.action_hint == "create_new"
    assert packet.top_articles == []
    assert len(packet.vault_structure) > 0


def test_empty_query_returns_create_new() -> None:
    builder = WikiContextBuilder.from_vault_dir(VAULT_DIR)
    packet = builder.build_context("   ")
    assert packet.action_hint == "create_new"
    assert packet.confidence == 0.0
