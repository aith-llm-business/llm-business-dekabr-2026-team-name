"""Парсер Obsidian vault: статьи, секции с заголовками и граф [[wikilinks]]."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
H2_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class VaultSection:
    """Один смысловой фрагмент (секция) статьи с привязкой к заголовку и пути."""

    chunk_id: str
    article_path: str
    folder: str
    article_title: str
    section_title: str
    text: str
    wikilinks: tuple[str, ...] = ()

    @property
    def contextualized_text(self) -> str:
        """Текст чанка с префиксом пути, заголовка статьи и раздела."""
        return (
            f"Каталог: {self.folder}\n"
            f"Статья: {self.article_title} ({self.article_path})\n"
            f"Раздел: {self.section_title}\n"
            f"{self.text}"
        )


@dataclass(frozen=True)
class VaultArticle:
    """Метаданные и секции одной Markdown-статьи."""

    path: str
    stem: str
    folder: str
    title: str
    raw_text: str
    outgoing_links: tuple[str, ...] = ()
    sections: tuple[VaultSection, ...] = ()


@dataclass
class ObsidianVault:
    """Загруженный Obsidian vault со статьями, чанками и графом ссылок."""

    root: Path
    articles: dict[str, VaultArticle] = field(default_factory=dict)
    sections: list[VaultSection] = field(default_factory=list)
    stem_to_path: dict[str, str] = field(default_factory=dict)
    link_graph: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, vault_dir: str | Path) -> ObsidianVault:
        root = Path(vault_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Obsidian vault не найден: {root}")

        vault = cls(root=root)
        md_files = sorted(root.rglob("*.md"))

        # Первый проход: индекс stem -> относительный путь
        for md in md_files:
            rel = md.relative_to(root).as_posix()
            vault.stem_to_path[md.stem.lower()] = rel

        # Второй проход: разбор статей, секций и ссылок
        for md in md_files:
            rel = md.relative_to(root).as_posix()
            folder = md.parent.relative_to(root).as_posix()
            if folder == ".":
                folder = ""
            raw = md.read_text(encoding="utf-8")
            h1_match = H1_RE.search(raw)
            article_title = h1_match.group(1).strip() if h1_match else md.stem

            resolved_links = cls._resolve_links(raw, vault.stem_to_path, self_path=rel)
            sections = cls._split_sections(
                rel=rel,
                folder=folder,
                article_title=article_title,
                raw=raw,
                stem_to_path=vault.stem_to_path,
            )

            article = VaultArticle(
                path=rel,
                stem=md.stem,
                folder=folder,
                title=article_title,
                raw_text=raw,
                outgoing_links=tuple(sorted(resolved_links)),
                sections=tuple(sections),
            )
            vault.articles[rel] = article
            vault.sections.extend(sections)

        # Строим ненаправленный 1-hop граф связей (outgoing + incoming)
        for path in vault.articles:
            vault.link_graph.setdefault(path, set())
        for path, article in vault.articles.items():
            for target in article.outgoing_links:
                vault.link_graph[path].add(target)
                vault.link_graph.setdefault(target, set()).add(path)

        return vault

    @staticmethod
    def _resolve_links(
        text: str, stem_to_path: dict[str, str], self_path: str
    ) -> set[str]:
        found: set[str] = set()
        for raw_link in WIKILINK_RE.findall(text):
            stem = Path(raw_link.strip()).stem.lower()
            target = stem_to_path.get(stem)
            if target and target != self_path:
                found.add(target)
        return found

    @classmethod
    def _split_sections(
        cls,
        rel: str,
        folder: str,
        article_title: str,
        raw: str,
        stem_to_path: dict[str, str],
    ) -> list[VaultSection]:
        matches = list(H2_RE.finditer(raw))
        if not matches:
            links = tuple(sorted(cls._resolve_links(raw, stem_to_path, rel)))
            return [
                VaultSection(
                    chunk_id=f"{rel}#0",
                    article_path=rel,
                    folder=folder,
                    article_title=article_title,
                    section_title="Обзор",
                    text=raw.strip(),
                    wikilinks=links,
                )
            ]

        sections: list[VaultSection] = []
        for idx, match in enumerate(matches):
            sec_title = match.group(1).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            body = raw[start:end].strip()
            if not body:
                continue
            links = tuple(sorted(cls._resolve_links(body, stem_to_path, rel)))
            sections.append(
                VaultSection(
                    chunk_id=f"{rel}#{idx + 1}",
                    article_path=rel,
                    folder=folder,
                    article_title=article_title,
                    section_title=sec_title,
                    text=body,
                    wikilinks=links,
                )
            )
        return sections

    def structure_tree(self) -> dict[str, list[str]]:
        """Возвращает дерево каталогов и статей для подсказки агенту."""
        tree: dict[str, list[str]] = {}
        for path, article in sorted(self.articles.items()):
            key = article.folder or "(root)"
            tree.setdefault(key, []).append(f"{path} — {article.title}")
        return tree

    def neighbors(self, article_path: str) -> list[str]:
        """Возвращает 1-hop связанные статьи из графа [[wikilinks]]."""
        return sorted(self.link_graph.get(article_path, set()))
