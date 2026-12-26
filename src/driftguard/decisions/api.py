"""Review API: the queue of held events, the verdicts on them, and what became of an event."""

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from driftguard.common.auth import token_check
from driftguard.common.logging import configure_logging, get_logger
from driftguard.common.metrics import REVIEWS_ANSWERED
from driftguard.common.settings import Settings, get_settings
from driftguard.data.registry import dataset_config, feature_names
from driftguard.decisions.live import LiveLog
from driftguard.decisions.reviews import AnsweredError, ReviewQueue
from driftguard.decisions.tables import connect
from driftguard.recovery.parts import part_name
from driftguard.recovery.segments import Segmenter

# ============= Constants =============

logger = get_logger("reviews")
VERDICTS = {"normal": 0, "attack": 1}
NAMES = {value: name for name, value in VERDICTS.items()}
MAX_LISTED = 500


# ============= Schemas =============


class Answer(BaseModel):
    """What a reviewer decided about one event."""

    verdict: Literal["normal", "attack"]
    reviewer: str = Field(min_length=1, max_length=64)


def named(row: dict, *columns: str) -> dict:
    """The same row with 0 and 1 in these columns replaced by their names."""
    return {**row, **{c: NAMES.get(row[c]) for c in columns}}


# ============= Application =============


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    """
    Build the review application.

    Parameters
    ----------
    settings : Settings or None
        Runtime settings.
    engine : Engine or None
        Decision log database; defaults to `DECISION_LOG_URL`.
    """
    settings = settings or get_settings()
    dataset = settings.dataset
    engine = engine or connect(settings.decision_log_url.get_secret_value())
    segments = Segmenter.from_config(dataset_config(dataset).data, feature_names(dataset)).names
    queue, log = ReviewQueue(engine, dataset), LiveLog(engine, dataset, segments)
    for verdict in VERDICTS:
        # present from the start; `increase()` does not see the first count of a new series
        REVIEWS_ANSWERED.labels(dataset=dataset, verdict=verdict)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_logging("reviews", settings.log_level)
        yield

    app = FastAPI(title="DriftGuard reviews", version="2.0.0", lifespan=lifespan)
    protected = [Depends(token_check(settings.admin_token.get_secret_value()))]

    @app.get("/healthz")
    def healthz() -> dict:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict:
        """Readiness probe: the decision log can be read."""
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1 FROM reviews LIMIT 1"))
        except SQLAlchemyError as exc:
            raise HTTPException(503, f"decision log: {type(exc).__name__}") from exc
        return {"ready": True}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus metrics."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/reviews", dependencies=protected)
    def reviews(limit: int = Query(50, ge=1, le=MAX_LISTED)) -> dict:
        """Events that wait for a person, oldest first."""
        waiting = [
            named(
                {
                    "event_id": group["id"],
                    "event_time": group["first_ms"],
                    "model_decision": group["decision"],
                    "score": group["high_score"],
                    **{c: group[c] for c in ("reason", "segment", "threshold", "model_version")},
                },
                "model_decision",
            )
            for group in queue.waiting(limit)
        ]
        return {"dataset": dataset, "open": queue.count(), "reviews": waiting}

    @app.post("/reviews/{event_id}", dependencies=protected)
    def answer(event_id: str, body: Answer) -> dict:
        """Decide one event; the first answer stays."""
        try:
            now_ms = int(time.time() * 1000)
            question = queue.group(event_id)["question"]
            queue.answer(event_id, VERDICTS[body.verdict], question, body.reviewer, now_ms)
        except KeyError as exc:
            raise HTTPException(404, "this event is not in the review queue") from exc
        except AnsweredError as exc:
            raise HTTPException(409, "this event has its answer already") from exc
        REVIEWS_ANSWERED.labels(dataset=dataset, verdict=body.verdict).inc()
        logger.info("review_answered", event_id=event_id, verdict=body.verdict)
        return decision(event_id)

    @app.get("/decisions/{event_id}", dependencies=protected)
    def decision(event_id: str) -> dict:
        """The decision about one event, and whether the model or a person made it."""
        try:
            return named(queue.outcome(event_id), "decision", "model_decision", "label")
        except KeyError as exc:
            raise HTTPException(404, "the log has no decision for this event") from exc

    @app.get("/actions", dependencies=protected)
    def actions(since_ms: int = Query(0, ge=0)) -> dict:
        """What the retraining strategy and the segment hold did from a day on, with the reasons."""
        return {"dataset": dataset, "actions": log.taken(since_ms)}

    @app.get("/strategy", dependencies=protected)
    def strategy() -> dict:
        """What serves, what runs in shadow, what is held, and the day that was judged last."""
        state = log.load_state()
        answer = {"dataset": dataset, "newest_event_ms": log.newest_event(), "strategy": None}
        if state is None:
            return answer
        keeper = state["keeper"]
        trial = keeper["trial"] or keeper["probation"]
        return {
            **answer,
            "strategy": state["strategy"],
            "day_ms": state["now_ms"],
            "serving": {name: keeper["model"][name] for name in ("version", "threshold", "recall")},
            "shadow": trial["candidate"]["version"] if trial else None,
            "held": [part_name(held["part"], segments) for held in state["hold"]["holds"]],
        }

    return app


def __getattr__(name: str):
    """Build the module-level `app` lazily so importing this module never needs settings."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
