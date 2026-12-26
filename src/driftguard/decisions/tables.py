"""Tables of the decision log and the migration runner."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    BigInteger,
    Column,
    Double,
    Engine,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    text,
)

from driftguard.recovery.parts import HELD_PART

# ============= Constants =============

MIGRATIONS = Path(__file__).parent / "migrations"
# one number for every process that migrates this database
MIGRATION_LOCK = 4_187_001
metadata = MetaData()


# ============= Tables =============

decisions = Table(
    "decisions",
    metadata,
    # one decision per event: a redelivered event keeps the first one
    Column("event_id", String(128), primary_key=True),
    Column("source", String(32), nullable=False),
    Column("event_time", BigInteger, nullable=False),
    Column("model_version", String(64), nullable=False),
    Column("score", Double, nullable=False),
    Column("threshold", Double, nullable=False),
    Column("decision", Integer, nullable=False),
    Column("segment", String(128), nullable=False),
    # answer of the model that ran in shadow, if one did and answered in time
    Column("shadow_version", String(64)),
    Column("shadow_score", Double),
    # why the event does not look like normal traffic; empty for an ordinary one
    Column("unusual", String(64)),
    Index("ix_decisions_source_event_time", "source", "event_time"),
)
labels = Table(
    "labels",
    metadata,
    Column("event_id", String(128), primary_key=True),
    Column("label", Integer, nullable=False),
    Column("label_time", BigInteger, nullable=False),
    Index("ix_labels_label_time", "label_time"),
)
# events that a person decides instead of the model
reviews = Table(
    "reviews",
    metadata,
    Column("event_id", String(128), primary_key=True),
    Column("source", String(32), nullable=False),
    Column("event_time", BigInteger, nullable=False),
    # a segment hold sent it, or a reason of its own (`own_reason` in recovery/parts.py)
    Column("reason", String(64), nullable=False, server_default=HELD_PART),
    # what the reviewer decided, who it was, and when (wall clock); empty while the review is open
    Column("verdict", Integer),
    Column("reviewer", String(64)),
    Column("answered_at", BigInteger),
    # day on which the segment hold used the verdict; it uses those on held parts only
    Column("used_ms", BigInteger),
    Index("ix_reviews_source_verdict", "source", "verdict", "event_time"),
)
# newest event time (decisions) or label time (labels) that each partition has delivered
progress = Table(
    "progress",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("stream", String(16), primary_key=True),
    Column("partition", Integer, primary_key=True),
    Column("position_ms", BigInteger, nullable=False),
)
# what the retraining strategy knows after its last step, as JSON
strategy_state = Table(
    "strategy_state",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("now_ms", BigInteger, nullable=False),
    Column("state", Text, nullable=False),
)
# every action of the strategy and of the segment hold with its evidence, as JSON
actions = Table(
    "actions",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("at_ms", BigInteger, primary_key=True),
    Column("number", Integer, primary_key=True),
    Column("kind", String(32), nullable=False),
    Column("reason", Text, nullable=False),
    Column("evidence", Text, nullable=False),
)


# ============= Database =============


def connect(url: str) -> Engine:
    """Engine for a decision log URL; a dropped connection is replaced before it is used."""
    return create_engine(url, pool_pre_ping=True)


def migrate(engine: Engine) -> None:
    """
    Bring the decision log's tables to the newest version; safe to run again.

    Every service that uses the log calls this when it starts. On Postgres a lock makes them take
    turns.
    """
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
