"""Add the rules that reviewers write, and what happened to them."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"


def upgrade() -> None:
    """Create the tables; there is no rule yet."""
    op.create_table(
        "rules",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("rule", sa.Integer, primary_key=True),
        sa.Column("version", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("conditions", sa.Text, nullable=False),
        sa.Column("decision", sa.Integer, nullable=False),
        sa.Column("written_ms", sa.BigInteger, nullable=False),
        sa.Column("state", sa.String(8), nullable=False),
        sa.Column("share", sa.Double, nullable=False),
        sa.Column("since_ms", sa.BigInteger),
        sa.Column("until_ms", sa.BigInteger),
    )
    op.create_table(
        "rule_changes",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("rule", sa.Integer, primary_key=True),
        sa.Column("version", sa.Integer, primary_key=True),
        sa.Column("number", sa.Integer, primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("share", sa.Double),
        sa.Column("reason", sa.Text),
        sa.Column("person", sa.String(64)),
        sa.Column("changed_at", sa.BigInteger, nullable=False),
        sa.Column("event_ms", sa.BigInteger, nullable=False),
    )


def downgrade() -> None:
    """Drop them."""
    for table in ("rule_changes", "rules"):
        op.drop_table(table)
