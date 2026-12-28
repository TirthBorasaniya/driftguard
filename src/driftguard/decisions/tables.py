"""Tables of the decision log and the migration runner."""

from pathlib import Path
from zlib import crc32

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    BigInteger,
    Column,
    Connection,
    Double,
    Engine,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.dialects import postgresql, sqlite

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
    # what rules decided instead of the model; empty where none did
    Column("rule_decision", Integer),
    # number of the newest transaction that changed what is decided about the event
    Column("change", BigInteger, nullable=False, server_default="0"),
    Index("ix_decisions_source_event_time", "source", "event_time"),
    Index("ix_decisions_source_change", "source", "change", "event_id"),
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
    # its group of near-identical events, and the question of the group that covers it
    Column("group_id", String(128), nullable=False),
    Column("question", Integer, nullable=False, server_default="1"),
    # what a reviewer sees of it, as JSON
    Column("details", Text),
    # number of the answer that decided it; empty while it waits
    Column("answer", Integer),
    # day on which the segment hold used the verdict; it uses those on held parts only
    Column("used_ms", BigInteger),
    Index("ix_reviews_group", "group_id", "answer"),
    Index("ix_reviews_source_event_time", "source", "event_time"),
)
# groups of near-identical events in review; an event that is like no other is a group of its own
review_groups = Table(
    "review_groups",
    metadata,
    # id of the first event
    Column("id", String(128), primary_key=True),
    Column("source", String(32), nullable=False),
    # what its events have in common, besides their sizes
    Column("reason", String(64), nullable=False),
    Column("segment", String(128), nullable=False),
    Column("model_version", String(64), nullable=False),
    Column("decision", Integer, nullable=False),
    Column("threshold", Double, nullable=False),
    # score from which an event without an alarm goes to review; empty for a model without one
    Column("review_threshold", Double),
    # events that went to review, and how many of them wait for an answer
    Column("events", Integer, nullable=False),
    Column("waiting", Integer, nullable=False),
    Column("question", Integer, nullable=False),
    Column("first_ms", BigInteger, nullable=False),
    Column("last_ms", BigInteger, nullable=False),
    Column("newest_event", String(128), nullable=False),
    Column("low_score", Double, nullable=False),
    Column("high_score", Double, nullable=False),
    # lowest and highest value of what a reviewer sees, and the hosts, as JSON
    Column("common", Text, nullable=False),
    Index("ix_review_groups_source_waiting", "source", "waiting", "first_ms"),
)
# every answer; a changed one is a new row, and the newest that covers a question counts
review_answers = Table(
    "review_answers",
    metadata,
    Column("group_id", String(128), primary_key=True),
    Column("number", Integer, primary_key=True),
    # newest question that it covers
    Column("question", Integer, nullable=False),
    # 1 for an attack, 0 for normal traffic, empty when the reviewer was not sure
    Column("verdict", Integer),
    # who answered, and when (wall clock)
    Column("reviewer", String(64), nullable=False),
    Column("answered_at", BigInteger, nullable=False),
    # events of the group that were in review by then
    Column("seen", Integer, nullable=False),
)
# what people have taught the system to decide; every edit is a new version
rules = Table(
    "rules",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("rule", Integer, primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("name", String(80), nullable=False),
    # conditions as JSON, and what they decide: 1 for an attack, 0 for normal traffic
    Column("conditions", Text, nullable=False),
    Column("decision", Integer, nullable=False),
    # newest event when it was written; its author may have seen everything before that
    Column("written_ms", BigInteger, nullable=False),
    # draft, silent, live, or ended, see `STATES` in rules/book.py
    Column("state", String(8), nullable=False),
    # share of its hits that it decides while it is live
    Column("share", Double, nullable=False),
    # event time from which it is checked on live traffic, and at which it ends
    Column("since_ms", BigInteger),
    Column("until_ms", BigInteger),
)
# everything that happened to a rule, by whom, and when (wall clock and event time)
rule_changes = Table(
    "rule_changes",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("rule", Integer, primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("number", Integer, primary_key=True),
    Column("kind", String(16), nullable=False),
    Column("share", Double),
    Column("reason", Text),
    # empty when the rule ended by itself
    Column("person", String(64)),
    Column("changed_at", BigInteger, nullable=False),
    Column("event_ms", BigInteger, nullable=False),
)
# events that met a rule while they were scored
rule_hits = Table(
    "rule_hits",
    metadata,
    Column("event_id", String(128), primary_key=True),
    Column("rule", Integer, primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("source", String(32), nullable=False),
    Column("event_time", BigInteger, nullable=False),
    # 1 if the rule decided the event, 0 if it only would have
    Column("decided", Integer, nullable=False),
    Index("ix_rule_hits_rule", "source", "rule", "version", "event_time"),
)
# windows in which the drift signals passed their limits
drift_events = Table(
    "drift_events",
    metadata,
    Column("source", String(32), primary_key=True),
    Column("window_id", String(64), primary_key=True),
    Column("detected_at", BigInteger, nullable=False),
    Column("severity", String(16), nullable=False),
    # value of every signal, as JSON
    Column("signals", Text, nullable=False),
)
# people who may sign in to the review screen
accounts = Table(
    "accounts",
    metadata,
    Column("name", String(64), primary_key=True),
    # what they may do, see `ROLES` in accounts.py
    Column("role", String(16), nullable=False),
    # scrypt hash with its salt and its cost
    Column("password", String(255), nullable=False),
    Column("created_at", BigInteger, nullable=False),
)
# who is signed in, and until when (wall clock)
sessions = Table(
    "sessions",
    metadata,
    # SHA-256 of the cookie, so that nobody can sign in with what this table holds
    Column("digest", String(64), primary_key=True),
    Column("account", String(64), nullable=False),
    Column("expires_at", BigInteger, nullable=False),
    Index("ix_sessions_account", "account"),
)
# attempts to sign in under a name since the last one that worked
sign_in_attempts = Table(
    "sign_in_attempts",
    metadata,
    Column("name", String(64), primary_key=True),
    Column("attempts", Integer, nullable=False),
    # newest attempt that was checked
    Column("last_at", BigInteger, nullable=False),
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


def insert(connection: Connection, table: Table):
    """The database's own INSERT, which can handle a row that exists already."""
    dialects = {"sqlite": sqlite.insert, "postgresql": postgresql.insert}
    return dialects[connection.dialect.name](table)


def take_turn(connection: Connection, source: str) -> int:
    """
    Wait until no other transaction changes this source, and return the number of this one.

    Readers follow the decisions by these numbers. Without turns, a transaction could become visible
    after one with a higher number, and a reader that had already passed that one would miss it. An
    answer and new events of the same group cannot miss each other either. On Postgres the lock ends
    with the transaction; SQLite has one writer anyway.
    """
    if connection.dialect.name == "postgresql":
        lock = {"key": crc32(source.encode())}
        connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), lock)
    newest = select(func.max(decisions.c.change)).where(decisions.c.source == source)
    return (connection.execute(newest).scalar_one() or 0) + 1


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
