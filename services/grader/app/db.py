"""Database operations for the grading worker.

Uses SQLAlchemy Core (synchronous) with psycopg2 so the single-threaded
worker can talk to PostgreSQL without an async event loop.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.engine import Engine

from app.config import DATA_DIR, DATABASE_URL

logger = logging.getLogger("grader.db")

# ---------------------------------------------------------------------------
# Engine (lazy singleton)
# ---------------------------------------------------------------------------

_engine: Engine | None = None


def _get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=3,
            connect_args={"connect_timeout": 10, "options": "-c statement_timeout=30000"},
        )
        logger.info("Database engine created for %s", DATABASE_URL)
    return _engine


# ---------------------------------------------------------------------------
# Table definitions (must match the API service's schema)
# ---------------------------------------------------------------------------

metadata = MetaData()

sessions_table = Table(
    "sessions",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("status", String(32), nullable=False),
    # Other columns exist but are not needed by the worker.
)

ml_models_table = Table(
    "ml_models",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("slug", String(64), unique=True, nullable=False),
    Column("name", String(255), nullable=False),
    Column("model_type", String(32), nullable=False),
    Column("description", Text, nullable=True),
    Column("version", String(64), nullable=True),
    Column("download_url", Text, nullable=True),
    Column("file_size_bytes", BigInteger, nullable=True),
    Column("file_path", Text, nullable=True),
    Column("status", String(32), nullable=False),
    Column("is_active", Boolean, default=False),
    Column("is_custom", Boolean, default=False),
    Column("created_at", DateTime(timezone=True), nullable=True),
    Column("updated_at", DateTime(timezone=True), nullable=True),
)

grading_results_table = Table(
    "grading_results",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, default=uuid.uuid4),
    Column(
        "session_id",
        UUID(as_uuid=True),
        ForeignKey("sessions.id"),
        nullable=False,
        unique=True,
    ),
    Column("workspace_volume", Float, nullable=True),
    Column("avg_speed", Float, nullable=True),
    Column("max_jerk", Float, nullable=True),
    Column("path_length", Float, nullable=True),
    Column("economy_of_motion", Float, nullable=True),
    Column("total_time", Float, nullable=True),
    Column("completed_at", DateTime(timezone=True), nullable=True),
    Column("error", Text, nullable=True),
    Column("warnings", JSONB, nullable=True),
    Column("grading_mode", String(32), nullable=True),
)

camera_config_table = Table(
    "camera_config",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("on_axis_serial", String(32), nullable=True),
    Column("off_axis_serial", String(32), nullable=True),
    Column("on_axis_swap_eyes", Boolean, nullable=False),
    Column("off_axis_swap_eyes", Boolean, nullable=False),
    Column("on_axis_rotation", Integer, nullable=False),
    Column("off_axis_rotation", Integer, nullable=False),
    Column("on_axis_flip_h", Boolean, nullable=False),
    Column("on_axis_flip_v", Boolean, nullable=False),
    Column("off_axis_flip_h", Boolean, nullable=False),
    Column("off_axis_flip_v", Boolean, nullable=False),
    Column("camera_fps", Integer, nullable=False),
    Column("on_axis_whitebalance_auto", Boolean, nullable=False),
    Column("off_axis_whitebalance_auto", Boolean, nullable=False),
    Column("on_axis_whitebalance_temperature", Integer, nullable=False),
    Column("off_axis_whitebalance_temperature", Integer, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=True),
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def _get_session_dir(session_id: str) -> str | None:
    """Look up the on_axis_path for a session and return its parent directory."""
    engine = _get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT on_axis_path FROM sessions WHERE id = :sid"),
            {"sid": session_id},
        ).first()
    if row and row[0]:
        return os.path.dirname(row[0])
    return None


def get_active_model_info(model_type: str | None = None) -> dict[str, Any] | None:
    """Return info about the active ML model for a given type, or None."""
    engine = _get_engine()
    stmt = ml_models_table.select().where(ml_models_table.c.is_active == True)  # noqa: E712
    if model_type:
        stmt = stmt.where(ml_models_table.c.model_type == model_type)
    with engine.begin() as conn:
        row = conn.execute(stmt.order_by(ml_models_table.c.created_at.asc())).first()
    if row is None:
        return None
    return {
        "id": row.id,
        "slug": row.slug,
        "model_type": row.model_type,
        "file_path": row.file_path,
    }


def update_session_status(session_id: str, status: str) -> None:
    """Set the ``status`` column on the sessions table."""

    engine = _get_engine()
    with engine.begin() as conn:
        conn.execute(
            sessions_table.update()
            .where(sessions_table.c.id == session_id)
            .values(status=status)
        )
    logger.info("Session %s: status -> %s", session_id, status)


def get_camera_config() -> dict[str, Any] | None:
    """Return the single persisted camera-config row, if present."""
    engine = _get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            camera_config_table.select().where(camera_config_table.c.id == 1)
        ).first()

    if row is None:
        return None

    return {
        "on_axis_serial": row.on_axis_serial,
        "off_axis_serial": row.off_axis_serial,
        "on_axis_swap_eyes": bool(row.on_axis_swap_eyes),
        "off_axis_swap_eyes": bool(row.off_axis_swap_eyes),
        "on_axis_rotation": int(row.on_axis_rotation),
        "off_axis_rotation": int(row.off_axis_rotation),
        "on_axis_flip_h": bool(row.on_axis_flip_h),
        "on_axis_flip_v": bool(row.on_axis_flip_v),
        "off_axis_flip_h": bool(row.off_axis_flip_h),
        "off_axis_flip_v": bool(row.off_axis_flip_v),
        "camera_fps": int(row.camera_fps),
        "on_axis_whitebalance_auto": bool(row.on_axis_whitebalance_auto),
        "off_axis_whitebalance_auto": bool(row.off_axis_whitebalance_auto),
        "on_axis_whitebalance_temperature": int(row.on_axis_whitebalance_temperature),
        "off_axis_whitebalance_temperature": int(row.off_axis_whitebalance_temperature),
    }


def save_results(
    session_id: str,
    results: dict[str, Any],
    grading_mode: str | None = None,
) -> None:
    """Persist grading results to the database and as JSON files.

    * Upserts a row in ``grading_results``.
    * Writes ``metrics.json`` and ``poses.json`` under the session's
      results directory at ``<DATA_DIR>/results/<session_id>/``.

    ``grading_mode`` labels the row ("local_degraded" for the v1 preview
    pipeline, NULL for the authoritative local v2 pipeline).  Mirrors the
    precedence guard in the API's /internal results ingest: a successful
    ``cloud_full`` row is never overwritten by a non-cloud_full result, and
    in that case ``metrics.json``/``poses.json`` are left untouched too.
    """

    metrics: dict = results.get("metrics", {})
    poses: list = results.get("poses", [])
    warnings: list = list(results.get("warnings") or [])
    pipeline_mode: str | None = results.get("pipeline_mode")
    timings: dict | None = results.get("timings")

    # Prepend pipeline metadata as a structured warning entry (avoids DB migration)
    if pipeline_mode and timings:
        total = sum(timings.values())
        parts = ", ".join(f"{k}: {v:.1f}s" for k, v in timings.items())
        warnings.insert(
            0,
            f"Pipeline info: pipeline={pipeline_mode}; total={total:.1f}s ({parts})",
        )

    now = datetime.now(timezone.utc)

    engine = _get_engine()
    with engine.begin() as conn:
        # Check whether a row already exists for this session.
        existing = conn.execute(
            grading_results_table.select().where(
                grading_results_table.c.session_id == session_id
            )
        ).first()

        # Precedence guard (mirrors routers/internal.py): authoritative
        # cloud_full results are never overwritten by degraded/local ones.
        # The session stays graded; only the metric/file overwrite is skipped.
        if (
            existing is not None
            and existing.grading_mode == "cloud_full"
            and existing.error is None
            and grading_mode != "cloud_full"
        ):
            logger.info(
                "Session %s: authoritative cloud_full results already exist; "
                "skipping %s result write",
                session_id,
                grading_mode or "local",
            )
            return

        values = {
            "session_id": session_id,
            "workspace_volume": metrics.get("workspace_volume"),
            "avg_speed": metrics.get("avg_speed"),
            "max_jerk": metrics.get("max_jerk"),
            "path_length": metrics.get("path_length"),
            "economy_of_motion": metrics.get("economy_of_motion"),
            "total_time": metrics.get("total_time"),
            "completed_at": now,
            "error": None,
            "warnings": warnings or None,
            "grading_mode": grading_mode,
        }

        if existing is not None:
            conn.execute(
                grading_results_table.update()
                .where(grading_results_table.c.session_id == session_id)
                .values(**values)
            )
        else:
            conn.execute(
                grading_results_table.insert().values(
                    id=uuid.uuid4(),
                    **values,
                )
            )

    # --- Write JSON files ---------------------------------------------------
    # Derive the results dir from the session's on_axis_path.
    # The on_axis_path looks like /data/users/<user_id>/<timestamp>/on_axis.svo2
    # We want /data/users/<user_id>/<timestamp>/results/
    session_dir = _get_session_dir(session_id)
    results_dir = os.path.join(session_dir, "results") if session_dir else os.path.join(DATA_DIR, "results", session_id)
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote %s", metrics_path)

    poses_path = os.path.join(results_dir, "poses.json")
    with open(poses_path, "w") as f:
        json.dump(poses, f, indent=2)
    logger.info("Wrote %s", poses_path)

    if pipeline_mode and timings:
        timings_path = os.path.join(results_dir, "timings.json")
        with open(timings_path, "w") as f:
            json.dump({"pipeline_mode": pipeline_mode, "timings": timings}, f, indent=2)
        logger.info("Wrote %s", timings_path)


def save_error(session_id: str, error_message: str) -> None:
    """Record an error against a grading session."""

    now = datetime.now(timezone.utc)
    engine = _get_engine()

    with engine.begin() as conn:
        existing = conn.execute(
            grading_results_table.select().where(
                grading_results_table.c.session_id == session_id
            )
        ).first()

        if existing is not None:
            conn.execute(
                grading_results_table.update()
                .where(grading_results_table.c.session_id == session_id)
                .values(error=error_message, completed_at=now)
            )
        else:
            conn.execute(
                grading_results_table.insert().values(
                    id=uuid.uuid4(),
                    session_id=session_id,
                    error=error_message,
                    completed_at=now,
                )
            )

    logger.info("Saved error for session %s", session_id)
