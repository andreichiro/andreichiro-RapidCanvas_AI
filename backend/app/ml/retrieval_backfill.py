"""Source-quality fallback evidence for retrieval misses."""

from __future__ import annotations

from collections.abc import Sequence

from app.ml import source_quality as sq
from app.ml.boundary import boundary_text, safe_limit
from app.schemas.domain import ContextDocument, Evidence


def with_quality_backfill(
    documents: Sequence[ContextDocument],
    evidence: Sequence[Evidence],
    *,
    limit: int,
) -> list[Evidence]:
    """Add primary eligible documents when vector retrieval misses them."""

    evidence_limit = safe_limit(limit)
    if evidence_limit == 0 or not evidence:
        return []
    if not all(isinstance(item, Evidence) for item in evidence):
        return list(evidence)
    merged = list(evidence)
    represented = {item.document_id for item in merged}
    for document in sorted(documents, key=_backfill_priority, reverse=True):
        if len(merged) >= evidence_limit:
            break
        if document.id in represented or not _backfill_eligible(document):
            continue
        merged.append(_backfill_evidence(document, len(merged) + 1))
        represented.add(document.id)
    return sorted(merged, key=lambda item: item.score, reverse=True)[:evidence_limit]


def _backfill_eligible(document: ContextDocument) -> bool:
    metadata = document.metadata
    if metadata.get("citation_eligible") is not True:
        return False
    if metadata.get("citation_role") != "primary":
        return False
    return bool(document.text.strip()) and _backfill_priority(document) >= 0.62


def _backfill_priority(document: ContextDocument) -> float:
    metadata = document.metadata
    score = _metadata_float(metadata.get("source_quality_score"))
    channel = sq.source_channel_prior(document)
    direct = 0.08 if metadata.get("linked_from_post") is True else 0.0
    return min(1.0, 0.72 * score + 0.20 * channel + direct)


def _backfill_evidence(document: ContextDocument, index: int) -> Evidence:
    return Evidence(
        id=f"EQ{index}",
        document_id=document.id,
        source_id=document.id,
        text=boundary_text(document.text, "backfill_document_text_failed")[:1200],
        score=_backfill_priority(document),
    )


def _metadata_float(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))  # type: ignore[arg-type]
    except Exception:
        return 0.0
