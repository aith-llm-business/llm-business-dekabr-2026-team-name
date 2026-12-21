"""CLI для быстрого ручного запуска сборки контекста по одной заметке."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .retriever import WikiContextBuilder

DEFAULT_VAULT = Path(__file__).resolve().parents[2] / "data" / "sample_vault"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сборка контекста из Obsidian vault по сырому тексту обновления."
    )
    parser.add_argument("note", help="Сырой текст обновления (фича, пайплайн, техдолг)")
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT, help="Путь к Obsidian vault")
    parser.add_argument("--top-k", type=int, default=3, help="Количество статей в выдаче")
    args = parser.parse_args()

    builder = WikiContextBuilder.from_vault_dir(args.vault)
    packet = builder.build_context(args.note, top_k=args.top_k)
    print(json.dumps(packet.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
