"""Add the events that met a rule while they were scored."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"


def upgrade() -> None:
    """Create the table; no rule has been checked yet."""
    op.create_table(
        "rule_hits",
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column("rule", sa.Integer, primary_key=True),
        sa.Column("version", sa.Integer, primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("event_time", sa.BigInteger, nullable=False),
        sa.Column("decided", sa.Integer, nullable=False),
    )
    op.create_index("ix_rule_hits_rule", "rule_hits", ["source", "rule", "version", "event_time"])


def downgrade() -> None:
    """Drop it."""
    op.drop_table("rule_hits")
