"""Fills the decision log from Kafka; runs as a thread in the consumer service."""

import threading
from collections.abc import Callable
from typing import Any

from confluent_kafka import KafkaException
from sqlalchemy.exc import DataError

from driftguard.common.logging import get_logger
from driftguard.common.metrics import (
    DECISION_LOG_FAILURES,
    DECISION_REPEATS,
    DECISIONS_RECORDED,
    REVIEWS_REQUESTED,
)
from driftguard.decisions.log import SqlDecisionLog
from driftguard.decisions.tables import migrate
from driftguard.recovery.parts import HELD_PART
from driftguard.recovery.segments import UNKNOWN

# ============= Constants =============

logger = get_logger("decisions.writer")
DECISIONS, LABELS = "decisions", "labels"
# event-time field of the records of each stream
TIME_FIELD = {DECISIONS: "event_time", LABELS: "label_time"}


# ============= Writer =============


class DecisionWriter:
    """
    Copies predictions and labels into the decision log.

    Scoring does not wait for the database: while it is down, predictions stay in Kafka and this
    thread tries again. Offsets are committed only after the transaction, so a crash in between or
    a refused commit repeats a batch, and a repeat changes nothing in the log. Both copies of an
    event that was scored twice have the same key and therefore arrive in order, so the first
    decision stays.

    Parameters
    ----------
    consumer : confluent_kafka.Consumer
        Subscribed to the prediction and label topics in a group of its own.
    streams : dict
        Topic to (`decisions` or `labels`, decoder).
    log : SqlDecisionLog
        Destination.
    batch_size : int
        Most messages per transaction.
    retry_s : float
        First pause after a failed write; it doubles up to 30 s.
    """

    def __init__(
        self,
        consumer,
        streams: dict[str, tuple[str, Callable[[bytes], dict[str, Any]]]],
        log: SqlDecisionLog,
        batch_size: int = 2000,
        retry_s: float = 1.0,
    ):
        self.consumer = consumer
        self.streams = streams
        self.log = log
        self.batch_size = batch_size
        self.retry_s = retry_s
        self._stop = threading.Event()
        # present from the start, so that an alert can tell zero from unknown
        DECISIONS_RECORDED.labels(dataset=log.source)
        for reason in ("database", "decode", "refused"):
            DECISION_LOG_FAILURES.labels(dataset=log.source, reason=reason)

    def _decode(self, messages: list) -> list[tuple[str, int, dict[str, Any]]]:
        """Stream, partition, and record of every message that belongs to this source."""
        rows = []
        for message in messages:
            stream, decode = self.streams[message.topic()]
            try:
                record = decode(message.value())
            except Exception as exc:  # noqa: BLE001
                # a record that cannot be decoded is counted and skipped; it must not stop the log
                DECISION_LOG_FAILURES.labels(dataset=self.log.source, reason="decode").inc()
                logger.error("decision_undecodable", offset=message.offset(), error=str(exc))
                continue
            if stream == DECISIONS:
                if record["dataset"] != self.log.source:
                    continue
                # predictions from before these fields existed lack them
                record["segment"] = record.get("segment") or UNKNOWN
                record["review"] = bool(record.get("review"))
                record["review_reason"] = record.get("review_reason") or HELD_PART
                # an event without a group asks for itself
                record["review_group"] = record.get("review_group") or record["event_id"]
                record["review_question"] = record.get("review_question") or 1
                for name in ("unusual", "review_details", "review_threshold", "rule_decision"):
                    record.setdefault(name, None)
                record.setdefault("rule_hits", [])
            rows.append((stream, message.partition(), record))
        return rows

    def _store(self, rows: list[tuple[str, int, dict[str, Any]]]) -> int:
        """
        Store decoded records in one transaction; returns the number of new decisions.

        If the database refuses a record, for example because its key is too long, the halves are
        stored apart until that record is alone. It is then left out, so it cannot stop the log.
        """
        records: dict[str, list[dict]] = {DECISIONS: [], LABELS: []}
        # newest event time that each partition delivered
        positions: dict[tuple[str, int], int] = {}
        for stream, partition, record in rows:
            records[stream].append(record)
            key = stream, partition
            positions[key] = max(positions.get(key, 0), int(record[TIME_FIELD[stream]]))
        source, repeats = self.log.source, self.log.repeats
        try:
            added = self.log.store(records[DECISIONS], records[LABELS], positions)
        except DataError as exc:
            if len(rows) == 1:
                DECISION_LOG_FAILURES.labels(dataset=source, reason="refused").inc()
                logger.error("decision_refused", stream=rows[0][0], error=str(exc.orig))
                return 0
            middle = len(rows) // 2
            return self._store(rows[:middle]) + self._store(rows[middle:])
        DECISIONS_RECORDED.labels(dataset=source).inc(added)
        DECISION_REPEATS.labels(dataset=source).inc(self.log.repeats - repeats)
        REVIEWS_REQUESTED.labels(dataset=source).inc(sum(p["review"] for p in records[DECISIONS]))
        return added

    def write(self, messages: list) -> int:
        """Store one batch and commit its offsets; returns the number of new decisions."""
        received = []
        for message in messages:
            if message.error():
                logger.warning("decision_message_error", error=str(message.error()))
            else:
                received.append(message)
        if not received:
            # nothing to commit, for example until the bootstrap has created the topics
            return 0
        added = self._store(self._decode(received))
        try:
            self.consumer.commit(asynchronous=False)
        except KafkaException as exc:
            # after an outage longer than the poll interval the group has dropped this consumer; it
            # joins again, and the same messages arrive once more
            logger.warning("decision_commit_refused", error=str(exc))
        return added

    def run(self) -> None:
        """Copy until `stop()` is called; a failed write is repeated with the same messages."""
        self._repeat(lambda: migrate(self.log.engine))
        while not self._stop.is_set():
            messages = self.consumer.consume(num_messages=self.batch_size, timeout=1.0)
            if messages:
                self._repeat(lambda messages=messages: self.write(messages))
        self.consumer.close()

    def _repeat(self, action: Callable[[], Any]) -> None:
        """
        Run a database action until it succeeds or the service stops.

        Nothing that goes wrong here may end the thread, because the log would then stand still
        until the next restart; an alert reports a log that stays behind.
        """
        pause = self.retry_s
        while not self._stop.is_set():
            try:
                action()
                return
            except Exception as exc:  # noqa: BLE001
                DECISION_LOG_FAILURES.labels(dataset=self.log.source, reason="database").inc()
                error = f"{type(exc).__name__}: {exc}"[:300]
                logger.error("decision_log_unavailable", error=error, retry_s=pause)
                self._stop.wait(pause)
                pause = min(2 * pause, 30.0)

    def stop(self) -> None:
        """Finish after the current batch; what is not stored is read again after a restart."""
        self._stop.set()
