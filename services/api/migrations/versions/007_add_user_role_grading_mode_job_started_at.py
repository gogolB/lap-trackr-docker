"""Add user role, grading mode, and session job_started_at columns.

Revision ID: 007
Revises: 006
Create Date: 2026-07-07
"""

import sqlalchemy as sa
from alembic import op

revision = "007"
down_revision = "006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    user_columns = {column["name"] for column in inspector.get_columns("users")}
    if "role" not in user_columns:
        op.add_column(
            "users",
            sa.Column("role", sa.String(length=32), nullable=False, server_default="trainee"),
        )

    grading_columns = {column["name"] for column in inspector.get_columns("grading_results")}
    if "grading_mode" not in grading_columns:
        op.add_column(
            "grading_results",
            sa.Column("grading_mode", sa.String(length=32), nullable=True),
        )

    session_columns = {column["name"] for column in inspector.get_columns("sessions")}
    if "job_started_at" not in session_columns:
        op.add_column(
            "sessions",
            sa.Column("job_started_at", sa.DateTime(timezone=True), nullable=True),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    session_columns = {column["name"] for column in inspector.get_columns("sessions")}
    if "job_started_at" in session_columns:
        op.drop_column("sessions", "job_started_at")

    grading_columns = {column["name"] for column in inspector.get_columns("grading_results")}
    if "grading_mode" in grading_columns:
        op.drop_column("grading_results", "grading_mode")

    user_columns = {column["name"] for column in inspector.get_columns("users")}
    if "role" in user_columns:
        op.drop_column("users", "role")
