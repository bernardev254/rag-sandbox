"""Append-only, correctable human review of persisted findings.

Rules:
- Findings are immutable; a review is a new row, never an edit or delete.
- A review decision is ``confirmed`` or ``dismissed``. Any decision may follow a
  prior one, so a mistaken decision is corrected by appending a new review.
- ``sequence`` is a per-finding monotonic counter assigned transactionally under
  a row lock (and guarded by a unique constraint for racing writers).
- The current status is the decision of the highest-sequence review, or
  ``pending_review`` when no review exists.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.cases.access import get_owned_case
from app.core.errors import ConflictError, NotFoundError
from app.discrepancy.types import ReviewDecision
from app.models.findings import FindingReview, StoredFinding

_MAX_REVIEW_ATTEMPTS = 3


class FindingReviewService:
    """Read findings and append human review decisions for an owned case."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(
        self,
        case_id: uuid.UUID,
        finding_id: uuid.UUID,
        owner_id: str,
    ) -> StoredFinding:
        case = await get_owned_case(self.session, case_id, owner_id)
        return await self._load(case.id, finding_id)

    async def review(
        self,
        case_id: uuid.UUID,
        finding_id: uuid.UUID,
        owner_id: str,
        *,
        decision: ReviewDecision,
        notes: str | None,
    ) -> StoredFinding:
        case = await get_owned_case(self.session, case_id, owner_id)

        for _attempt in range(_MAX_REVIEW_ATTEMPTS):
            finding = await self._load(case.id, finding_id, for_update=True)
            sequence = (finding.reviews[-1].sequence if finding.reviews else 0) + 1
            review = FindingReview(
                finding_id=finding.id,
                decision=decision.value,
                reviewer=owner_id,
                notes=notes,
                sequence=sequence,
            )
            self.session.add(review)
            try:
                await self.session.commit()
            except IntegrityError:
                # Another writer took this sequence; reload and retry.
                await self.session.rollback()
                continue
            return await self._load(case.id, finding_id)

        raise ConflictError("The finding was reviewed concurrently. Retry the request.")

    async def _load(
        self,
        case_id: uuid.UUID,
        finding_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> StoredFinding:
        statement = (
            select(StoredFinding)
            .options(selectinload(StoredFinding.reviews))
            .where(
                StoredFinding.id == finding_id,
                StoredFinding.case_id == case_id,
            )
            .execution_options(populate_existing=True)
        )
        if for_update:
            statement = statement.with_for_update()
        finding = await self.session.scalar(statement)
        if finding is None:
            raise NotFoundError(f"Finding '{finding_id}' was not found.")
        return finding


__all__ = ["FindingReviewService"]
