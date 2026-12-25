"""Create the decisions and labels tables."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    """Create both tables; the primary keys allow one decision and one label per event."""
    op.create_table(
        "decisions",
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("event_time", sa.BigInteger, nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("score", sa.Double, nullable=False),
        sa.Column("threshold", sa.Double, nullable=False),
        sa.Column("decision", sa.Integer, nullable=False),
        sa.Column("segment", sa.String(128), nullable=False),
    )
    op.create_table(
        "labels",
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column("label", sa.Integer, nullable=False),
        sa.Column("label_time", sa.BigInteger, nullable=False),
    )
    op.create_index("ix_labels_label_time", "labels", ["label_time"])


def downgrade() -> None:
    """Drop both tables."""
    op.drop_table("labels")
    op.drop_table("decisions")
