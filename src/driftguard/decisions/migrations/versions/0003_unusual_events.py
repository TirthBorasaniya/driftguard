"""Add why an event is unusual to its decision, and why it is reviewed to its review."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    """Every review so far comes from a held part."""
    op.add_column("decisions", sa.Column("unusual", sa.String(64)))
    reason = sa.Column("reason", sa.String(64), nullable=False, server_default="held part")
    op.add_column("reviews", reason)


def downgrade() -> None:
    """Drop both columns."""
    op.drop_column("reviews", "reason")
    op.drop_column("decisions", "unusual")
