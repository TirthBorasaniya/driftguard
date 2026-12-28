"""Add what rules decided about an event instead of the model."""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"


def upgrade() -> None:
    """No rule has decided anything so far."""
    op.add_column("decisions", sa.Column("rule_decision", sa.Integer))


def downgrade() -> None:
    """The model decides again."""
    op.drop_column("decisions", "rule_decision")
