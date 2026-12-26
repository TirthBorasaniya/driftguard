"""Group reviews into questions, keep every answer, number the changes, and add drift events."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    """Every review so far becomes a group of one event, with the answer that it has."""
    change = sa.Column("change", sa.BigInteger, nullable=False, server_default="0")
    op.add_column("decisions", change)
    op.execute("UPDATE decisions SET change = 1")
    op.create_index("ix_decisions_source_change", "decisions", ["source", "change", "event_id"])
    op.create_table(
        "review_groups",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("reason", sa.String(64), nullable=False),
        sa.Column("segment", sa.String(128), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("decision", sa.Integer, nullable=False),
        sa.Column("threshold", sa.Double, nullable=False),
        sa.Column("review_threshold", sa.Double),
        sa.Column("events", sa.Integer, nullable=False),
        sa.Column("waiting", sa.Integer, nullable=False),
        sa.Column("question", sa.Integer, nullable=False),
        sa.Column("first_ms", sa.BigInteger, nullable=False),
        sa.Column("last_ms", sa.BigInteger, nullable=False),
        sa.Column("newest_event", sa.String(128), nullable=False),
        sa.Column("low_score", sa.Double, nullable=False),
        sa.Column("high_score", sa.Double, nullable=False),
        sa.Column("common", sa.Text, nullable=False),
    )
    waiting = ["source", "waiting", "first_ms"]
    op.create_index("ix_review_groups_source_waiting", "review_groups", waiting)
    op.create_table(
        "review_answers",
        sa.Column("group_id", sa.String(128), primary_key=True),
        sa.Column("number", sa.Integer, primary_key=True),
        sa.Column("question", sa.Integer, nullable=False),
        sa.Column("verdict", sa.Integer),
        sa.Column("reviewer", sa.String(64), nullable=False),
        sa.Column("answered_at", sa.BigInteger, nullable=False),
        sa.Column("seen", sa.Integer, nullable=False),
    )
    op.create_table(
        "drift_events",
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("window_id", sa.String(64), primary_key=True),
        sa.Column("detected_at", sa.BigInteger, nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("signals", sa.Text, nullable=False),
    )
    group_id = sa.Column("group_id", sa.String(128), nullable=False, server_default="")
    op.add_column("reviews", group_id)
    question = sa.Column("question", sa.Integer, nullable=False, server_default="1")
    op.add_column("reviews", question)
    op.add_column("reviews", sa.Column("details", sa.Text))
    op.add_column("reviews", sa.Column("answer", sa.Integer))
    op.execute("UPDATE reviews SET group_id = event_id")
    op.execute("UPDATE reviews SET answer = 1 WHERE verdict IS NOT NULL")
    op.execute(
        """
        INSERT INTO review_groups (
            id, source, reason, segment, model_version, decision, threshold, events, waiting,
            question, first_ms, last_ms, newest_event, low_score, high_score, common
        )
        SELECT r.event_id, r.source, r.reason, d.segment, d.model_version, d.decision, d.threshold,
            1, CASE WHEN r.verdict IS NULL THEN 1 ELSE 0 END, 1, r.event_time, r.event_time,
            r.event_id, d.score, d.score, '{}'
        FROM reviews r JOIN decisions d ON d.event_id = r.event_id
        """
    )
    op.execute(
        """
        INSERT INTO review_answers
            (group_id, number, question, verdict, reviewer, answered_at, seen)
        SELECT event_id, 1, 1, verdict, reviewer, answered_at, 1
        FROM reviews WHERE verdict IS NOT NULL
        """
    )
    op.drop_index("ix_reviews_source_verdict", "reviews")
    for column in ("verdict", "reviewer", "answered_at"):
        op.drop_column("reviews", column)
    op.create_index("ix_reviews_group", "reviews", ["group_id", "answer"])
    op.create_index("ix_reviews_source_event_time", "reviews", ["source", "event_time"])


def downgrade() -> None:
    """Give every event its newest verdict back and drop what was added."""
    op.drop_index("ix_reviews_source_event_time", "reviews")
    op.drop_index("ix_reviews_group", "reviews")
    op.add_column("reviews", sa.Column("verdict", sa.Integer))
    op.add_column("reviews", sa.Column("reviewer", sa.String(64)))
    op.add_column("reviews", sa.Column("answered_at", sa.BigInteger))
    for column in ("verdict", "reviewer", "answered_at"):
        op.execute(
            f"UPDATE reviews SET {column} = (SELECT a.{column} FROM review_answers a WHERE "
            "a.group_id = reviews.group_id AND a.number = reviews.answer)"
        )
    op.create_index("ix_reviews_source_verdict", "reviews", ["source", "verdict", "event_time"])
    for column in ("answer", "details", "question", "group_id"):
        op.drop_column("reviews", column)
    for table in ("drift_events", "review_answers", "review_groups"):
        op.drop_table(table)
    op.drop_index("ix_decisions_source_change", "decisions")
    op.drop_column("decisions", "change")
