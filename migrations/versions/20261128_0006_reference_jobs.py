"""reference jobs: allow processing_jobs.kind = 'reference'

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-28
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD = ("ingest", "analyze", "redetect", "highlight")
NEW = (*OLD, "reference")


def _check(kinds: tuple[str, ...]) -> str:
    return "kind IN (" + ", ".join(f"'{k}'" for k in kinds) + ")"


def upgrade() -> None:
    op.drop_constraint(op.f("ck_processing_jobs_job_kind"), "processing_jobs", type_="check")
    op.create_check_constraint(op.f("ck_processing_jobs_job_kind"), "processing_jobs", _check(NEW))


def downgrade() -> None:
    op.execute("DELETE FROM processing_jobs WHERE kind = 'reference'")
    op.drop_constraint(op.f("ck_processing_jobs_job_kind"), "processing_jobs", type_="check")
    op.create_check_constraint(op.f("ck_processing_jobs_job_kind"), "processing_jobs", _check(OLD))
