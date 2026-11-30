"""Score retrieval on the benchmark v2 fixture index with recall@k and MRR."""

import argparse
import json
from pathlib import Path

from signalforge.config import RuntimeConfig
from signalforge.evaluation.cutoff import resolve_k
from signalforge.evaluation.dataset import load_dataset
from signalforge.evaluation.fixture_index import (
    DEFAULT_FIXTURE_DATASET,
    DEFAULT_FIXTURE_QDRANT_PATH,
    build_fixture_index,
    retrieve_for_case,
)
from signalforge.evaluation.metrics import CaseScore, RunSummary, score_case, summarize
from signalforge.vector_store import create_qdrant_client


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.dataset)
    if not dataset.corpus:
        raise SystemExit(f"{args.dataset} has no corpus; recall and MRR need a v2 dataset.")
    cases = dataset.cases
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            raise SystemExit(f"No case found for id: {args.case_id}")

    print(f"Dataset version: {dataset.version}")
    print(f"Dataset content SHA-256: {dataset.content_hash}")

    client = create_qdrant_client(args.qdrant_path)
    try:
        fixture = build_fixture_index(
            dataset,
            client=client,
            qdrant_path=args.qdrant_path,
            embedding_model=args.model,
            rebuild=args.rebuild,
        )
        print(f"Fixture collection: {fixture.collection} ({'reused' if fixture.reused else 'built'})")
        print()
        scores = []
        for case in cases:
            k = resolve_k(case["expected"], args.limit)
            results = retrieve_for_case(client, fixture, case, limit=args.limit)
            labels = [result.payload.get("label", "") for result in results]
            score = score_case(case, labels, k)
            scores.append(score)
            print_case(case, score, labels, k)
    finally:
        client.close()

    summary = summarize(scores, [case["id"] for case in cases])
    print_summary(summary)
    if args.json:
        write_json(args.json, dataset=dataset, model=args.model, limit=args.limit, scores=scores, summary=summary)
        print(f"\nWrote {args.json}")


def print_case(case: dict, score: CaseScore | None, labels: list[str], k: int) -> None:
    if score is None:
        print(f"SKIP {case['id']} [{case.get('query_class')}] no required passages; retrieved {len(labels)}")
        return
    rank = score.first_hit_rank
    print(
        f"{case['id']} [{score.query_class}] k={k} "
        f"recall@k={score.recall:.2f} ({len(score.found)}/{len(score.required)}) "
        f"RR={score.reciprocal_rank:.2f} (first hit: {rank if rank else 'none'})"
    )
    for missed in sorted(score.missed):
        print(f"  - missed {missed}")


def print_summary(summary: RunSummary) -> None:
    print()
    overall = summary.overall
    print(f"Mean recall@k: {overall.recall:.3f}  MRR: {overall.mrr:.3f}  over {overall.scored} cases")
    for name, group in summary.by_query_class.items():
        print(f"  {name:<20} recall@k={group.recall:.3f}  MRR={group.mrr:.3f}  (n={group.scored})")
    if summary.unscored_case_ids:
        print(f"Not scored (no required passages): {', '.join(summary.unscored_case_ids)}")


def write_json(path: Path, *, dataset, model: str, limit: int, scores, summary: RunSummary) -> None:
    def metric(group):
        return {"scored": group.scored, "recall_at_k": group.recall, "mrr": group.mrr}

    report = {
        "dataset_version": dataset.version,
        "dataset_sha256": dataset.content_hash,
        "embedding_model": model,
        "default_k": limit,
        "overall": metric(summary.overall),
        "by_query_class": {name: metric(group) for name, group in summary.by_query_class.items()},
        "unscored_case_ids": list(summary.unscored_case_ids),
        "cases": [
            {
                "id": score.case_id,
                "query_class": score.query_class,
                "k": score.k,
                "recall_at_k": score.recall,
                "reciprocal_rank": score.reciprocal_rank,
                "first_hit_rank": score.first_hit_rank,
                "retrieved": list(score.retrieved),
                "missed": sorted(score.missed),
            }
            for score in scores
            if score is not None
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    config = RuntimeConfig.from_environment()
    parser = argparse.ArgumentParser(
        description="Score retrieval against benchmark v2 relevance labels (recall@k and MRR)."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_FIXTURE_DATASET))
    parser.add_argument("--case-id", help="Score one case by id.")
    parser.add_argument("--qdrant-path", default=DEFAULT_FIXTURE_QDRANT_PATH)
    parser.add_argument("--model", default=config.embedding_model)
    parser.add_argument("--limit", type=int, default=5, help="Default k when a case sets no top_k.")
    parser.add_argument("--rebuild", action="store_true", help="Re-embed the fixture corpus first.")
    parser.add_argument("--json", type=Path, help="Also write a JSON report to this path.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
