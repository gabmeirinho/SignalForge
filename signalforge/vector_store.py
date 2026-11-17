import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlparse

from qdrant_client import QdrantClient, models


DEFAULT_EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-small-en"
DEFAULT_COLLECTION = "sec_chunks"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    score: float
    payload: dict


def create_qdrant_client(target: str | Path) -> QdrantClient:
    target = str(target)
    parsed = urlparse(target)
    if parsed.scheme in {"http", "https"}:
        return QdrantClient(url=target)
    if parsed.scheme:
        raise ValueError(
            "Unsupported Qdrant target scheme. Use an http(s) URL for server mode "
            "or a filesystem path for embedded local mode."
        )

    qdrant_path = Path(target)
    qdrant_path.parent.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_path))


def ensure_collection(
    client: QdrantClient,
    *,
    collection_name: str,
    embedding_model: str,
) -> None:
    client.set_model(embedding_model)
    vector_size = client.get_embedding_size(embedding_model)

    if client.collection_exists(collection_name):
        collection = client.get_collection(collection_name)
        existing_size = collection.config.params.vectors.size
        if existing_size != vector_size:
            raise ValueError(
                f"Collection {collection_name!r} has vector size {existing_size}, "
                f"but model {embedding_model!r} produces {vector_size}"
            )
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )


def index_chunks(
    client: QdrantClient,
    *,
    rows: Iterable,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 16,
    progress_callback: Callable[[int], None] | None = None,
) -> list[tuple[int, str]]:
    rows = list(rows)
    ensure_collection(
        client,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )

    indexed = []
    rows_by_accession = defaultdict(list)
    for row in rows:
        rows_by_accession[row["accession_number"]].append(row)

    for accession_number, filing_rows in rows_by_accession.items():
        current_vector_ids = set()
        indexed_count = 0

        for start in range(0, len(filing_rows), batch_size):
            batch = filing_rows[start : start + batch_size]
            points = []

            for row in batch:
                vector_id = make_vector_id(
                    accession_number=accession_number,
                    section_id=row["section_id"],
                    chunk_index=row["chunk_index"],
                )
                payload = {
                    "chunk_source": "sec_filing",
                    "chunk_id": row["chunk_id"],
                    "filing_id": row["filing_id"],
                    "accession_number": accession_number,
                    "ticker": row["ticker"],
                    "cik": row["cik"],
                    "company_name": row["company_name"],
                    "form_type": row["form_type"],
                    "filing_date": row["filing_date"],
                    "period_of_report": row["period_of_report"],
                    "section_id": row["section_id"],
                    "section_title": row["section_title"],
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "embedding_model": embedding_model,
                }
                points.append(
                    models.PointStruct(
                        id=vector_id,
                        vector=models.Document(text=row["text"], model=embedding_model),
                        payload=payload,
                    )
                )
                current_vector_ids.add(vector_id)
                indexed.append((int(row["chunk_id"]), vector_id))

            result = client.upsert(collection_name=collection_name, points=points, wait=True)
            if result.status != models.UpdateStatus.COMPLETED:
                raise RuntimeError(
                    f"Qdrant upsert did not complete for {accession_number}: {result.status}"
                )
            indexed_count += len(points)
            if progress_callback:
                progress_callback(indexed_count)

        delete_obsolete_points(
            client,
            collection_name=collection_name,
            accession_number=accession_number,
            current_vector_ids=current_vector_ids,
        )
        stored_vector_ids = fetch_vector_ids_for_accession(
            client,
            collection_name=collection_name,
            accession_number=accession_number,
        )
        if stored_vector_ids != current_vector_ids:
            raise RuntimeError(
                f"Qdrant verification failed for {accession_number}: "
                f"expected {len(current_vector_ids)} points, found {len(stored_vector_ids)}"
            )

    return indexed


def index_document_chunks(
    client: QdrantClient,
    *,
    rows: Iterable,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 16,
    progress_callback: Callable[[int], None] | None = None,
) -> list[tuple[int, str]]:
    rows = list(rows)
    ensure_collection(
        client,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )

    indexed = []
    rows_by_document = defaultdict(list)
    for row in rows:
        rows_by_document[row["document_id"]].append(row)

    for document_id, document_rows in rows_by_document.items():
        current_vector_ids = set()
        indexed_count = 0

        for start in range(0, len(document_rows), batch_size):
            batch = document_rows[start : start + batch_size]
            points = []

            for row in batch:
                vector_id = make_document_vector_id(
                    document_id=int(document_id),
                    chunk_index=int(row["chunk_index"]),
                )
                payload = document_payload_from_row(row, embedding_model=embedding_model)
                points.append(
                    models.PointStruct(
                        id=vector_id,
                        vector=models.Document(text=row["text"], model=embedding_model),
                        payload=payload,
                    )
                )
                current_vector_ids.add(vector_id)
                indexed.append((int(row["document_chunk_id"]), vector_id))

            result = client.upsert(collection_name=collection_name, points=points, wait=True)
            if result.status != models.UpdateStatus.COMPLETED:
                raise RuntimeError(
                    f"Qdrant upsert did not complete for document {document_id}: {result.status}"
                )
            indexed_count += len(points)
            if progress_callback:
                progress_callback(indexed_count)

        delete_obsolete_document_points(
            client,
            collection_name=collection_name,
            document_id=int(document_id),
            current_vector_ids=current_vector_ids,
        )
        stored_vector_ids = fetch_vector_ids_for_document(
            client,
            collection_name=collection_name,
            document_id=int(document_id),
        )
        if stored_vector_ids != current_vector_ids:
            raise RuntimeError(
                f"Qdrant verification failed for document {document_id}: "
                f"expected {len(current_vector_ids)} points, found {len(stored_vector_ids)}"
            )

    return indexed


def document_payload_from_row(row, *, embedding_model: str) -> dict:
    return {
        "chunk_source": "document",
        "document_chunk_id": row["document_chunk_id"],
        "document_id": row["document_id"],
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "source_type": row["source_type"],
        "ownership": row["ownership"],
        "trust_level": row["trust_level"],
        "url": row["url"],
        "title": row["title"],
        "author": row["author"],
        "published_at": row["published_at"],
        "fetched_at": row["fetched_at"],
        "document_type": row["document_type"],
        "ticker": row["ticker"],
        "company_name": row["company_name"],
        "chunk_index": row["chunk_index"],
        "text": row["text"],
        "embedding_model": embedding_model,
    }


def delete_obsolete_points(
    client: QdrantClient,
    *,
    collection_name: str,
    accession_number: str,
    current_vector_ids: set[str],
) -> set[str]:
    existing_vector_ids = fetch_vector_ids_for_accession(
        client,
        collection_name=collection_name,
        accession_number=accession_number,
    )
    obsolete_vector_ids = existing_vector_ids - current_vector_ids

    if obsolete_vector_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=sorted(obsolete_vector_ids)),
            wait=True,
        )

    return obsolete_vector_ids


def delete_obsolete_document_points(
    client: QdrantClient,
    *,
    collection_name: str,
    document_id: int,
    current_vector_ids: set[str],
) -> set[str]:
    existing_vector_ids = fetch_vector_ids_for_document(
        client,
        collection_name=collection_name,
        document_id=document_id,
    )
    obsolete_vector_ids = existing_vector_ids - current_vector_ids

    if obsolete_vector_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=sorted(obsolete_vector_ids)),
            wait=True,
        )

    return obsolete_vector_ids


def fetch_vector_ids_for_accession(
    client: QdrantClient,
    *,
    collection_name: str,
    accession_number: str,
    page_size: int = 256,
) -> set[str]:
    accession_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="accession_number",
                match=models.MatchValue(value=accession_number),
            )
        ]
    )
    vector_ids = set()
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=accession_filter,
            limit=page_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        vector_ids.update(str(record.id) for record in records)

        if next_offset is None:
            break
        offset = next_offset

    return vector_ids


def fetch_vector_ids_for_document(
    client: QdrantClient,
    *,
    collection_name: str,
    document_id: int,
    page_size: int = 256,
) -> set[str]:
    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="chunk_source",
                match=models.MatchValue(value="document"),
            ),
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
        ]
    )
    vector_ids = set()
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=document_filter,
            limit=page_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        vector_ids.update(str(record.id) for record in records)

        if next_offset is None:
            break
        offset = next_offset

    return vector_ids


def semantic_search(
    client: QdrantClient,
    *,
    query: str,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    limit: int = 5,
    ticker: str | None = None,
    section_id: str | None = None,
    accession_numbers: list[str] | None = None,
    chunk_source: str | None = None,
) -> list[SearchResult]:
    client.set_model(embedding_model)
    conditions = []

    if chunk_source:
        conditions.append(
            models.FieldCondition(key="chunk_source", match=models.MatchValue(value=chunk_source))
        )
    if ticker:
        conditions.append(
            models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.upper()))
        )
    if section_id:
        conditions.append(
            models.FieldCondition(key="section_id", match=models.MatchValue(value=section_id.upper()))
        )
    if accession_numbers is not None:
        if not accession_numbers:
            return []
        conditions.append(
            models.FieldCondition(
                key="accession_number",
                match=models.MatchAny(any=accession_numbers),
            )
        )

    query_filter = models.Filter(must=conditions) if conditions else None
    response = client.query_points(
        collection_name=collection_name,
        query=models.Document(text=query, model=embedding_model),
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )

    return [
        SearchResult(score=point.score, payload=point.payload or {}) for point in response.points
    ]


def count_points_by_payload(
    client: QdrantClient,
    *,
    collection_name: str,
    payload: dict[str, object],
    exact: bool = True,
) -> int:
    if not client.collection_exists(collection_name):
        return 0

    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in payload.items()
    ]
    count_filter = models.Filter(must=conditions) if conditions else None
    result = client.count(
        collection_name=collection_name,
        count_filter=count_filter,
        exact=exact,
    )
    return int(result.count)


def retrieve_chunks(
    client: QdrantClient,
    *,
    query: str,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    limit: int = 5,
    tickers: list[str] | None = None,
    section_ids: list[str] | None = None,
    accession_numbers: list[str] | None = None,
    accession_numbers_by_ticker: dict[str, list[str]] | None = None,
    intent: str = "summary",
    time_scope: str = "latest",
) -> list[SearchResult]:
    tickers = [ticker.upper() for ticker in tickers or []]
    section_ids = [section_id.upper() for section_id in section_ids or []]

    if intent == "comparison" and len(tickers) > 1:
        return retrieve_comparison_chunks(
            client,
            query=query,
            collection_name=collection_name,
            embedding_model=embedding_model,
            limit=limit,
            tickers=tickers,
            section_ids=section_ids,
            accession_numbers=accession_numbers,
            accession_numbers_by_ticker=accession_numbers_by_ticker,
        )

    if (
        accession_numbers
        and len(accession_numbers) > 1
        and (intent == "trend" or time_scope in {"all_available", "latest_and_previous"})
    ):
        return retrieve_period_chunks(
            client,
            query=query,
            collection_name=collection_name,
            embedding_model=embedding_model,
            limit=limit,
            tickers=tickers,
            section_ids=section_ids,
            accession_numbers=accession_numbers,
        )

    results = []
    for ticker in tickers or [None]:
        for section_id in section_ids or [None]:
            results.extend(
                semantic_search(
                    client,
                    query=query,
                    collection_name=collection_name,
                    embedding_model=embedding_model,
                    limit=limit,
                    ticker=ticker,
                    section_id=section_id,
                    accession_numbers=accession_numbers,
                )
            )
        results.extend(
            semantic_search(
                client,
                query=query,
                collection_name=collection_name,
                embedding_model=embedding_model,
                limit=limit,
                ticker=ticker,
                chunk_source="document",
            )
        )

    return _dedupe_results(results)[:limit]


def retrieve_period_chunks(
    client: QdrantClient,
    *,
    query: str,
    collection_name: str,
    embedding_model: str,
    limit: int,
    tickers: list[str],
    section_ids: list[str],
    accession_numbers: list[str],
) -> list[SearchResult]:
    groups = []

    for accession_number in accession_numbers:
        accession_results = []
        for ticker in tickers or [None]:
            for section_id in section_ids or [None]:
                accession_results.extend(
                    semantic_search(
                        client,
                        query=query,
                        collection_name=collection_name,
                        embedding_model=embedding_model,
                        limit=limit,
                        ticker=ticker,
                        section_id=section_id,
                        accession_numbers=[accession_number],
                    )
                )

        groups.append(_dedupe_results(accession_results))

    # Uploaded documents have no filing year, so they get no guaranteed share:
    # they only compete for slots left after every filing has its equal share.
    documents = []
    for ticker in tickers or [None]:
        documents.extend(
            semantic_search(
                client,
                query=query,
                collection_name=collection_name,
                embedding_model=embedding_model,
                limit=limit,
                ticker=ticker,
                chunk_source="document",
            )
        )

    labels = [
        _filing_label(accession_number, group)
        for accession_number, group in zip(accession_numbers, groups, strict=True)
    ]
    return _allocate_by_score(groups, limit, extras=documents, labels=labels)


def _filing_label(accession_number: str, group: list[SearchResult]) -> str:
    year = (group[0].payload.get("filing_date") or "")[:4] if group else ""
    return f"{year} ({accession_number})" if year.isdigit() else accession_number


def retrieve_comparison_chunks(
    client: QdrantClient,
    *,
    query: str,
    collection_name: str,
    embedding_model: str,
    limit: int,
    tickers: list[str],
    section_ids: list[str],
    accession_numbers: list[str] | None,
    accession_numbers_by_ticker: dict[str, list[str]] | None,
) -> list[SearchResult]:
    groups = []

    for ticker in tickers:
        ticker_results = []
        ticker_accessions = (
            accession_numbers_by_ticker.get(ticker)
            if accession_numbers_by_ticker is not None
            else accession_numbers
        )

        for section_id in section_ids or [None]:
            ticker_results.extend(
                semantic_search(
                    client,
                    query=query,
                    collection_name=collection_name,
                    embedding_model=embedding_model,
                    limit=limit,
                    ticker=ticker,
                    section_id=section_id,
                    accession_numbers=ticker_accessions,
                )
            )
        ticker_results.extend(
            semantic_search(
                client,
                query=query,
                collection_name=collection_name,
                embedding_model=embedding_model,
                limit=limit,
                ticker=ticker,
                chunk_source="document",
            )
        )

        groups.append(_dedupe_results(ticker_results))

    return _allocate_by_score(groups, limit, labels=tickers)


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    deduped = []
    seen = set()
    for result in sorted(results, key=lambda result: result.score, reverse=True):
        key = _result_key(result)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(result)
    return deduped


def _result_key(result: SearchResult):
    payload = result.payload
    return payload.get("document_chunk_id") or payload.get("chunk_id") or (
        payload.get("chunk_source"),
        payload.get("accession_number"),
        payload.get("document_id"),
        payload.get("section_id"),
        payload.get("chunk_index"),
    )


def _allocate_by_score(
    groups: list[list[SearchResult]],
    k: int,
    *,
    extras: list[SearchResult] | None = None,
    labels: list[str] | None = None,
) -> list[SearchResult]:
    """Pick exactly k results (or all there are) balanced across groups.

    Each group is a ticker or filing, already sorted best first. Slots are filled
    in rounds: every group offers its next-best result, and a full round is taken
    whole so each group gets an equal share. The last, partial round goes to the
    highest scores, so the leftover slots favour the strongest groups and no group
    gets more than one extra. A group that runs out drops out and the others fill
    its slots in later rounds.

    ``extras`` (uploaded-document chunks in trend queries) get no guaranteed
    share: they only compete in the partial round and fill slots the groups
    cannot. The result is sorted by score so ranks are meaningful.

    When k is smaller than the number of groups, some groups cannot get a slot;
    a warning names them using ``labels`` (one per group). Selection is unchanged.
    """
    if k <= 0:
        return []

    selected: list[SearchResult] = []
    seen = set()
    queues = [_unseen(group, seen) for group in groups]
    pending_extras = list(extras or [])

    def take(result: SearchResult) -> None:
        seen.add(_result_key(result))
        selected.append(result)

    while len(selected) < k:
        queues = [_unseen(queue, seen) for queue in queues]
        queues = [queue for queue in queues if queue]
        if not queues:
            break
        round_candidates = [queue.pop(0) for queue in queues]
        slots = k - len(selected)
        if len(round_candidates) <= slots:
            for result in round_candidates:
                if _result_key(result) not in seen:  # same chunk in two groups
                    take(result)
            continue

        pool = round_candidates + _unseen(pending_extras, seen)
        for result in _dedupe_results(pool)[:slots]:
            take(result)
        break

    for result in _dedupe_results(_unseen(pending_extras, seen))[: k - len(selected)]:
        take(result)

    if k < len(groups):
        _warn_about_groups_left_out(groups, seen, k=k, labels=labels)

    return sorted(selected, key=lambda result: result.score, reverse=True)


def _warn_about_groups_left_out(
    groups: list[list[SearchResult]],
    selected_keys: set,
    *,
    k: int,
    labels: list[str] | None,
) -> None:
    """Log the groups that had results but got no slot because k < groups."""
    left_out = [
        labels[index] if labels else f"group {index}"
        for index, group in enumerate(groups)
        if group and not any(_result_key(result) in selected_keys for result in group)
    ]
    if left_out:
        logger.warning(
            "k=%d is smaller than the %d groups, so these got no results: %s",
            k,
            len(groups),
            ", ".join(left_out),
        )


def _unseen(results: list[SearchResult], seen: set) -> list[SearchResult]:
    return [result for result in results if _result_key(result) not in seen]


def make_vector_id(accession_number: str, section_id: str, chunk_index: int) -> str:
    key = f"{accession_number}:{section_id}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def make_document_vector_id(document_id: int, chunk_index: int) -> str:
    key = f"document:{document_id}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
