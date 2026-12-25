"""Tables of the decision log and the migration runner."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import BigInteger, Column, Double, Engine, Index, Integer, MetaData, String, Table

# ============= Constants =============

MIGRATIONS = Path(__file__).parent / "migrations"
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
)
labels = Table(
    "labels",
    metadata,
    Column("event_id", String(128), primary_key=True),
    Column("label", Integer, nullable=False),
    Column("label_time", BigInteger, nullable=False),
    Index("ix_labels_label_time", "label_time"),
)


# ============= Migration =============


def migrate(engine: Engine) -> None:
    """Bring the decision log's tables to the newest version; safe to run again."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
