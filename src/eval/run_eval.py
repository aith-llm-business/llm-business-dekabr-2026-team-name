"""Скрипт замера качества сборки контекста WikiWeaver на golden_set.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.context_builder import WikiContextBuilder

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAULT = ROOT / "data" / "sample_vault"
DEFAULT_GOLDEN = ROOT / "data" / "golden_set.json"
DEFAULT_OUT = ROOT / "results" / "eval_results.json"


def evaluate(
    vault_dir: Path = DEFAULT_VAULT,
    golden_path: Path = DEFAULT_GOLDEN,
    top_k: int = 3,
    min_score_threshold: float = 0.30,
) -> dict:
    builder = WikiContextBuilder.from_vault_dir(
        vault_dir, min_score_threshold=min_score_threshold
    )
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    per_case: list[dict] = []

    update_cases = 0
    hits_at_k = 0
    recall_top_k_sum = 0.0
    recall_with_links_sum = 0.0
    mrr_sum = 0.0

    no_match_cases = 0
    no_match_correct = 0

    action_correct = 0
    by_category: dict[str, dict[str, int]] = {}

    for case in cases:
        cat = case["category"]
        by_category.setdefault(cat, {"total": 0, "passed": 0})
        by_category[cat]["total"] += 1

        packet = builder.build_context(case["raw_note"], top_k=top_k)
        expected = case["expected_articles"]
        expected_set = set(expected)
        expected_action = case["expected_action"]

        is_action_ok = packet.action_hint == expected_action
        if is_action_ok:
            action_correct += 1

        if expected_action == "update":
            update_cases += 1
            top_set = set(packet.top_articles)
            all_set = set(packet.all_context_articles)

            hit = bool(expected_set & top_set)
            if hit:
                hits_at_k += 1

            recall_k = len(expected_set & top_set) / len(expected_set)
            recall_all = len(expected_set & all_set) / len(expected_set)
            recall_top_k_sum += recall_k
            recall_with_links_sum += recall_all

            rr = 0.0
            for rank, art in enumerate(packet.top_articles, 1):
                if art in expected_set:
                    rr = 1.0 / rank
                    break
            mrr_sum += rr

            passed = is_action_ok and (recall_all == 1.0)
        else:
            no_match_cases += 1
            hit = None
            recall_k = None
            recall_all = None
            rr = None
            passed = is_action_ok
            if is_action_ok:
                no_match_correct += 1

        if passed:
            by_category[cat]["passed"] += 1

        per_case.append(
            {
                "id": case["id"],
                "category": cat,
                "raw_note": case["raw_note"],
                "expected_action": expected_action,
                "predicted_action": packet.action_hint,
                "confidence": packet.confidence,
                "expected_articles": expected,
                "top_articles": packet.top_articles,
                "linked_articles": packet.linked_articles,
                "hit_at_k": hit,
                "recall_at_k": round(recall_k, 4) if recall_k is not None else None,
                "recall_with_links": round(recall_all, 4) if recall_all is not None else None,
                "reciprocal_rank": round(rr, 4) if rr is not None else None,
                "passed": passed,
            }
        )

    summary = {
        "total_cases": len(cases),
        "update_cases": update_cases,
        "no_match_cases": no_match_cases,
        "top_k": top_k,
        "min_score_threshold": min_score_threshold,
        "metrics": {
            "hit_rate_at_k": round(hits_at_k / update_cases, 4) if update_cases else 0.0,
            "recall_at_k": round(recall_top_k_sum / update_cases, 4) if update_cases else 0.0,
            "recall_with_wikilinks": round(recall_with_links_sum / update_cases, 4) if update_cases else 0.0,
            "mrr": round(mrr_sum / update_cases, 4) if update_cases else 0.0,
            "no_match_accuracy": round(no_match_correct / no_match_cases, 4) if no_match_cases else 0.0,
            "action_accuracy": round(action_correct / len(cases), 4) if cases else 0.0,
            "overall_pass_rate": round(
                sum(1 for r in per_case if r["passed"]) / len(cases), 4
            )
            if cases
            else 0.0,
        },
        "by_category": by_category,
        "cases": per_case,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Замер качества сборки контекста WikiWeaver.")
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.30)
    args = parser.parse_args()

    report = evaluate(
        vault_dir=args.vault,
        golden_path=args.golden,
        top_k=args.top_k,
        min_score_threshold=args.threshold,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    m = report["metrics"]
    print(f"=== WikiWeaver Context Builder Evaluation (top_k={args.top_k}, threshold={args.threshold}) ===")
    print(f"Всего кейсов: {report['total_cases']} (update={report['update_cases']}, create_new={report['no_match_cases']})")
    print(f"Hit Rate@{args.top_k}:          {m['hit_rate_at_k']:.2%}")
    print(f"Recall@{args.top_k}:            {m['recall_at_k']:.2%}")
    print(f"Recall (top-K + links): {m['recall_with_wikilinks']:.2%}")
    print(f"MRR:                   {m['mrr']:.4f}")
    print(f"No-Match Accuracy:     {m['no_match_accuracy']:.2%}")
    print(f"Action Accuracy:       {m['action_accuracy']:.2%}")
    print(f"Overall Pass Rate:     {m['overall_pass_rate']:.2%}")
    print("\nПо категориям:")
    for cat, stats in report["by_category"].items():
        print(f"  {cat:8s}: {stats['passed']}/{stats['total']}")

    failed = [c for c in report["cases"] if not c["passed"]]
    if failed:
        print(f"\nОшибки ({len(failed)}):")
        for c in failed:
            print(
                f"  [{c['id']}] ({c['category']}) conf={c['confidence']} "
                f"action={c['predicted_action']} (exp={c['expected_action']}) "
                f"top={c['top_articles']} exp={c['expected_articles']}"
            )
    print(f"\nДетальный отчёт сохранён в: {args.out}")


if __name__ == "__main__":
    main()
