"""The single rule for which retrieved results an evaluation may count.

Metrics are "@k": only the first k results count. Retrieval should never return
more than k, but the evaluation does not rely on that. It cuts to k itself and
reports an overflow as a failure, so a retrieval bug cannot quietly make the
benchmark easier.
"""

from typing import Sequence, TypeVar

T = TypeVar("T")


def resolve_k(expected: dict, default: int) -> int:
    """The case's own ``top_k`` when it sets one, otherwise the run's default."""
    return int(expected.get("top_k") or default)


def cut_at_k(results: Sequence[T], k: int) -> tuple[list[T], list[str]]:
    """Return the first k results and a failure message if retrieval returned more."""
    failures = []
    if len(results) > k:
        failures.append(
            f"retrieval returned {len(results)} results for k={k}; "
            f"only the first {k} were scored"
        )
    return list(results[:k]), failures
