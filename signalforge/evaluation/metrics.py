"""Rank-aware retrieval metrics graded against benchmark v2 relevance labels.

Both metrics count only *required* passages (grade 2): the evidence an answer
needs. Related passages (grade 1) are acceptable to retrieve but do not earn
credit, so a retriever cannot score well by surfacing on-topic filler.

* recall@k: the share of a case's required passages found in its first k results.
* reciprocal rank: 1 / the rank of the first required passage in the results,
  or 0 when none was retrieved. Its mean over cases is MRR.

Missing-evidence cases have no relevant passages, so neither metric is defined
for them. They are left out of the means and counted separately.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from signalforge.evaluation.dataset import REQUIRED


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    query_class: str
    k: int
    retrieved: tuple[str, ...]
    required: frozenset[str]
    recall: float
    reciprocal_rank: float

    @property
    def found(self) -> frozenset[str]:
        return self.required & frozenset(self.retrieved)

    @property
    def missed(self) -> frozenset[str]:
        return self.required - self.found

    @property
    def first_hit_rank(self) -> int | None:
        """1-based rank of the first required passage, or None if none was retrieved."""
        for rank, label in enumerate(self.retrieved, start=1):
            if label in self.required:
                return rank
        return None


@dataclass(frozen=True)
class MetricSummary:
    scored: int
    recall: float
    mrr: float


@dataclass(frozen=True)
class RunSummary:
    overall: MetricSummary
    by_query_class: dict[str, MetricSummary]
    unscored_case_ids: tuple[str, ...]


def required_labels(case: dict) -> frozenset[str]:
    return frozenset(item["label"] for item in case.get("relevant") or () if item["grade"] == REQUIRED)


def recall_at_k(retrieved: Sequence[str], required: Iterable[str]) -> float:
    """Share of required labels present in ``retrieved``; the caller cuts it to k first."""
    required = frozenset(required)
    if not required:
        raise ValueError("recall is undefined without required passages")
    return len(required & frozenset(retrieved)) / len(required)


def reciprocal_rank(retrieved: Sequence[str], required: Iterable[str]) -> float:
    """1 / rank of the first required label in ``retrieved``, or 0.0 when there is none."""
    required = frozenset(required)
    if not required:
        raise ValueError("reciprocal rank is undefined without required passages")
    for rank, label in enumerate(retrieved, start=1):
        if label in required:
            return 1.0 / rank
    return 0.0


def score_case(case: dict, retrieved: Sequence[str], k: int) -> CaseScore | None:
    """Score one case's retrieved labels, or return None for a case with nothing to find.

    ``retrieved`` must already be cut to the first k results (see ``cut_at_k``).
    """
    if len(retrieved) > k:
        raise ValueError(f"{case['id']}: {len(retrieved)} results passed for k={k}; cut them first")
    required = required_labels(case)
    if not required:
        return None
    return CaseScore(
        case_id=case["id"],
        query_class=case.get("query_class", "unknown"),
        k=k,
        retrieved=tuple(retrieved),
        required=required,
        recall=recall_at_k(retrieved, required),
        reciprocal_rank=reciprocal_rank(retrieved, required),
    )


def summarize(scores: Iterable[CaseScore | None], case_ids: Sequence[str]) -> RunSummary:
    """Mean recall@k and MRR overall and per query class.

    ``case_ids`` lines up with ``scores``; ids whose score is None are reported as unscored.
    """
    scored: list[CaseScore] = []
    unscored: list[str] = []
    for case_id, score in zip(case_ids, scores, strict=True):
        if score is None:
            unscored.append(case_id)
        else:
            scored.append(score)

    by_class: dict[str, list[CaseScore]] = defaultdict(list)
    for score in scored:
        by_class[score.query_class].append(score)

    return RunSummary(
        overall=_mean(scored),
        by_query_class={name: _mean(group) for name, group in sorted(by_class.items())},
        unscored_case_ids=tuple(unscored),
    )


def _mean(scores: Sequence[CaseScore]) -> MetricSummary:
    if not scores:
        return MetricSummary(scored=0, recall=0.0, mrr=0.0)
    return MetricSummary(
        scored=len(scores),
        recall=sum(score.recall for score in scores) / len(scores),
        mrr=sum(score.reciprocal_rank for score in scores) / len(scores),
    )
