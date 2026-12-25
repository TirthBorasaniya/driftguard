"""Add shadow scores, the review queue, read progress, and the state of the strategy."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    """Extend the decisions and create the tables that the live strategy needs."""
    op.add_column("decisions", sa.Column("shadow_version", sa.String(64)))
    op.add_column("decisions", sa.Column("shadow_score", sa.Double))
    op.create_index("ix_decisions_source_event_time", "decisions", ["source", "event_time"])
    op.create_table(
        "reviews",
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("event_time", sa.BigInteger, nullable=False),
        sa.Column("verdict", sa.Integer),
        sa.Column("reviewer", sa.String(64)),
        sa.Column("answered_at", sa.BigInteger),
        sa.Column("used_ms", sa.BigInteger),
    )
    op.create_index("ix_reviews_source_verdict", "reviews", ["source", "verdict", "event_time"])
    op.create_table(
        "progress",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("stream", sa.String(16), primary_key=True),
        sa.Column("partition", sa.Integer, primary_key=True),
        sa.Column("position_ms", sa.BigInteger, nullable=False),
    )
    op.create_table(
        "strategy_state",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("now_ms", sa.BigInteger, nullable=False),
        sa.Column("state", sa.Text, nullable=False),
    )
    op.create_table(
        "actions",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("at_ms", sa.BigInteger, primary_key=True),
        sa.Column("number", sa.Integer, primary_key=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("evidence", sa.Text, nullable=False),
    )


def downgrade() -> None:
    """Drop the added tables and columns."""
    for table in ("actions", "strategy_state", "progress", "reviews"):
        op.drop_table(table)
    op.drop_index("ix_decisions_source_event_time", "decisions")
    op.drop_column("decisions", "shadow_score")
    op.drop_column("decisions", "shadow_version")
