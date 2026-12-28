"""Гибридный сборщик контекста для WikiWeaver (BM25 + char n-gram TF-IDF + [[wikilinks]])."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .vault import ObsidianVault, VaultSection

TOKEN_RE = re.compile(r"[a-zа-яё0-9][a-zа-яё0-9_-]*", re.IGNORECASE)

STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "к", "по", "для", "от", "до", "из", "у",
    "о", "об", "при", "за", "через", "над", "под", "как", "что", "это", "или",
    "но", "а", "не", "же", "бы", "ли", "все", "всё", "всех", "его", "её", "их",
    "мы", "вы", "они", "он", "она", "тут", "там", "где", "когда", "если", "то",
    "так", "уже", "ещё", "еще", "надо", "нужно", "можно", "теперь", "после",
    "перед", "между", "the", "a", "an", "to", "of", "in", "on", "for", "and",
    "or", "with", "from", "by", "is", "are", "be", "as", "at", "that", "this",
}


def tokenize_words(text: str) -> list[str]:
    """Токенизация рус/англ текста с фильтрацией стоп-слов и лёгкой нормализацией."""
    raw_tokens = TOKEN_RE.findall(text.lower().replace("ё", "е"))
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok in STOPWORDS:
            continue
        # Разбиваем составные идентификаторы вида auth-service / order_events
        parts = [p for p in re.split(r"[-_]", tok) if len(p) > 1 and p not in STOPWORDS]
        if len(parts) > 1:
            tokens.append(tok)
            tokens.extend(parts)
        else:
            tokens.append(tok)
    return tokens


def extract_char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Символьные n-граммы по словам: ловят русские падежи и морфологию без стеммера."""
    words = [w for w in TOKEN_RE.findall(text.lower().replace("ё", "е")) if len(w) >= 3 and w not in STOPWORDS]
    grams: list[str] = []
    for w in words:
        padded = f"^{w}$"
        for n in range(n_min, n_max + 1):
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


@dataclass(frozen=True)
class RetrievedChunk:
    """Один найденный фрагмент wiki с оценками релевантности."""

    chunk_id: str
    article_path: str
    article_title: str
    section_title: str
    score: float
    bm25_score: float
    tfidf_score: float
    snippet: str
    wikilinks: tuple[str, ...] = ()


@dataclass
class ContextPacket:
    """Итоговый пакет контекста, который передаётся в LLM для подготовки diff."""

    query: str
    action_hint: str  # "update" | "create_new"
    confidence: float
    top_articles: list[str] = field(default_factory=list)
    linked_articles: list[str] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    vault_structure: dict[str, list[str]] = field(default_factory=dict)

    @property
    def all_context_articles(self) -> list[str]:
        """Объединённый список статей (найденные + 1-hop связанные) без дубликатов."""
        seen: set[str] = set()
        result: list[str] = []
        for p in [*self.top_articles, *self.linked_articles]:
            if p not in seen:
                seen.add(p)
                result.append(p)
        return result

    def to_dict(self) -> dict:
        data = asdict(self)
        data["all_context_articles"] = self.all_context_articles
        return data


class WikiContextBuilder:
    """Гибридный поиск по Obsidian vault: Okapi BM25 + Char N-gram TF-IDF + [[wikilinks]]."""

    def __init__(
        self,
        vault: ObsidianVault,
        bm25_weight: float = 0.50,
        tfidf_weight: float = 0.50,
        min_score_threshold: float = 0.30,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.vault = vault
        self.bm25_weight = bm25_weight
        self.tfidf_weight = tfidf_weight
        self.min_score_threshold = min_score_threshold
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self._sections: list[VaultSection] = vault.sections
        self._n_docs = len(self._sections)

        # Индекс BM25 по словам
        self._doc_word_counts: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._word_df: Counter[str] = Counter()

        # Индекс TF-IDF по символьным n-граммам
        self._doc_ngram_counts: list[Counter[str]] = []
        self._ngram_df: Counter[str] = Counter()

        for sec in self._sections:
            ctx_text = sec.contextualized_text
            words = tokenize_words(ctx_text)
            wc = Counter(words)
            self._doc_word_counts.append(wc)
            self._doc_lengths.append(len(words))
            for w in wc:
                self._word_df[w] += 1

            ngrams = extract_char_ngrams(ctx_text)
            nc = Counter(ngrams)
            self._doc_ngram_counts.append(nc)
            for ng in nc:
                self._ngram_df[ng] += 1

        self._avg_dl = (
            sum(self._doc_lengths) / self._n_docs if self._n_docs else 1.0
        )

        # Предвычисляем TF-IDF векторы и их L2-нормы для каждого чанка
        self._ngram_idf: dict[str, float] = {
            ng: math.log((1 + self._n_docs) / (1 + df)) + 1.0
            for ng, df in self._ngram_df.items()
        }
        self._doc_tfidf_vecs: list[dict[str, float]] = []
        self._doc_tfidf_norms: list[float] = []
        for nc in self._doc_ngram_counts:
            vec = {
                ng: (1.0 + math.log(cnt)) * self._ngram_idf[ng]
                for ng, cnt in nc.items()
            }
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_tfidf_vecs.append(vec)
            self._doc_tfidf_norms.append(norm)

    @classmethod
    def from_vault_dir(cls, vault_dir: str | Path, **kwargs) -> WikiContextBuilder:
        return cls(ObsidianVault.load(vault_dir), **kwargs)

    def _score_bm25(self, query_words: list[str], doc_idx: int) -> float:
        if not query_words or self._n_docs == 0:
            return 0.0
        wc = self._doc_word_counts[doc_idx]
        dl = self._doc_lengths[doc_idx]
        score = 0.0
        for w in set(query_words):
            tf = wc.get(w, 0)
            if tf == 0:
                continue
            df = self._word_df.get(w, 0)
            idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * dl / self._avg_dl)
            score += idf * (tf * (self.bm25_k1 + 1.0)) / denom
        return score

    def _score_tfidf(self, query_vec: dict[str, float], query_norm: float, doc_idx: int) -> float:
        if not query_vec:
            return 0.0
        doc_vec = self._doc_tfidf_vecs[doc_idx]
        dot = sum(val * doc_vec[ng] for ng, val in query_vec.items() if ng in doc_vec)
        return dot / (query_norm * self._doc_tfidf_norms[doc_idx])

    def build_context(
        self,
        raw_note: str,
        top_k: int = 3,
        expand_links_for_top: int = 2,
    ) -> ContextPacket:
        """Собирает контекст для LLM по сырому тексту обновления."""
        query = raw_note.strip()
        if not query or not self._sections:
            return ContextPacket(
                query=query,
                action_hint="create_new",
                confidence=0.0,
                vault_structure=self.vault.structure_tree(),
            )

        q_words = tokenize_words(query)
        q_ngrams = Counter(extract_char_ngrams(query))
        q_vec = {
            ng: (1.0 + math.log(cnt)) * self._ngram_idf[ng]
            for ng, cnt in q_ngrams.items()
            if ng in self._ngram_idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[float, float, float, VaultSection]] = []
        for idx, sec in enumerate(self._sections):
            bm25 = self._score_bm25(q_words, idx)
            tfidf = self._score_tfidf(q_vec, q_norm, idx)
            # Мягкая нормализация BM25 в [0, 1] без искажения абсолютной уверенности
            bm25_norm = 1.0 - math.exp(-bm25 / 6.0) if bm25 > 0 else 0.0
            hybrid = self.bm25_weight * bm25_norm + self.tfidf_weight * tfidf
            scored.append((hybrid, bm25, tfidf, sec))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0] if scored else 0.0

        if best_score < self.min_score_threshold:
            return ContextPacket(
                query=query,
                action_hint="create_new",
                confidence=round(best_score, 4),
                vault_structure=self.vault.structure_tree(),
            )

        # Берём top_k уникальных статей (лучший чанк на статью), сохраняя порядок
        top_chunks: list[RetrievedChunk] = []
        top_articles: list[str] = []
        seen_articles: set[str] = set()
        for hybrid, bm25, tfidf, sec in scored:
            if sec.article_path in seen_articles:
                continue
            if hybrid < self.min_score_threshold * 0.65 and top_chunks:
                break
            seen_articles.add(sec.article_path)
            top_articles.append(sec.article_path)
            top_chunks.append(
                RetrievedChunk(
                    chunk_id=sec.chunk_id,
                    article_path=sec.article_path,
                    article_title=sec.article_title,
                    section_title=sec.section_title,
                    score=round(hybrid, 4),
                    bm25_score=round(bm25, 4),
                    tfidf_score=round(tfidf, 4),
                    snippet=sec.text[:400],
                    wikilinks=sec.wikilinks,
                )
            )
            if len(top_chunks) >= top_k:
                break

        # 1-hop расширение по графу [[wikilinks]] для первых expand_links_for_top статей
        linked: list[str] = []
        linked_seen = set(top_articles)
        for art_path in top_articles[:expand_links_for_top]:
            for neighbor in self.vault.neighbors(art_path):
                if neighbor not in linked_seen:
                    linked_seen.add(neighbor)
                    linked.append(neighbor)

        return ContextPacket(
            query=query,
            action_hint="update",
            confidence=round(best_score, 4),
            top_articles=top_articles,
            linked_articles=linked,
            chunks=top_chunks,
            vault_structure=self.vault.structure_tree(),
        )
