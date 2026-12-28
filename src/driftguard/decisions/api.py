"""Review API: questions for people, their answers, final decisions, and the state of the system."""

import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.exceptions import RedisError
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from driftguard.common.auth import token_check
from driftguard.common.clock import DAY_MS, MINUTE_MS, day_start
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging, get_logger
from driftguard.common.metrics import REVIEWS_ANSWERED
from driftguard.common.settings import REPO_ROOT, Settings, get_settings
from driftguard.data.registry import dataset_config, feature_names, named_values
from driftguard.decisions import shapes
from driftguard.decisions.accounts import (
    REVIEWER,
    SESSION_MS,
    Accounts,
    Caller,
    LockedError,
    RefusedError,
)
from driftguard.decisions.live import LiveLog
from driftguard.decisions.reviews import AnsweredError, OutdatedError, ReviewQueue
from driftguard.decisions.tables import connect
from driftguard.features.offline import OfflineStore, offline_tables
from driftguard.recovery.held import day_so_far
from driftguard.recovery.parts import part_name
from driftguard.recovery.segments import Segmenter
from driftguard.rules.api import rules_router
from driftguard.rules.book import RuleBook
from driftguard.rules.record import RuleRecords

# ============= Constants =============

logger = get_logger("reviews")
VERDICTS = {"normal": 0, "attack": 1, "unsure": None}
NAMES = {0: "normal", 1: "attack"}
MAX_LISTED, MAX_DECISIONS = 500, 5000
# a hold that started before a group explains it; older ones are not looked for
LOOK_BACK_MS = 60 * DAY_MS
COOKIE = "driftguard_session"
# the review screen as `npm run build` leaves it
PAGE = REPO_ROOT / "web" / "dist"
# the page loads nothing from elsewhere, no other page can frame it, and no response is cached
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}


# ============= Access =============


def _now_ms() -> int:
    return int(time.time() * 1000)


class Page(StaticFiles):
    """The review screen; its assets change their names with their content, so they can be kept."""

    async def get_response(self, path: str, scope) -> Response:
        """The file, with a lifetime if it is an asset."""
        response = await super().get_response(path, scope)
        if path.startswith("assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


# ============= Shapes =============


def _group(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "model_decision": NAMES[row["decision"]]}


def _outcome(row: dict[str, Any]) -> dict[str, Any]:
    names = ("decision", "model_decision", "rule_decision", "label")
    return {**row, **{name: NAMES.get(row[name]) for name in names}}


def _detail(
    row: dict[str, Any], about: dict[str, Any], actions: list[dict[str, Any]]
) -> dict[str, Any]:
    """A group of the queue as the API shows it, next to what is usual for its model."""
    usual = about.get("usual", {})
    ranges = []
    for name, (low, high) in row["common"].get("values", {}).items():
        usual_low, usual_high = usual.get(name, (None, None))
        shown = {"name": name, "low": low, "high": high}
        ranges.append({**shown, "usual_low": usual_low, "usual_high": usual_high})
    began = day_start(row["first_ms"])
    return {
        **_group(row),
        "common": ranges,
        "hosts": {kind: len(keys) for kind, keys in row["common"].get("hosts", {}).items()},
        "answers": [{**a, "verdict": NAMES.get(a["verdict"], "unsure")} for a in row["answers"]],
        "examples": [
            {**e, "values": e["details"].get("values", {}), "hosts": e["details"].get("hosts", {})}
            for e in row["examples"]
        ],
        "actions": [
            action
            for action in actions
            if action["at_ms"] >= began
            or action["evidence"].get("part", "").startswith(f"{row['segment']}, ")
        ],
    }


def _model_status(state: dict[str, Any], segments: list[str]) -> dict[str, Any]:
    """What the saved state of the strategy says about the models and the held parts."""
    keeper = state["keeper"]
    kind = "trial" if keeper["trial"] else "probation"
    trial = keeper["trial"] or keeper["probation"]
    model = {name: keeper["model"][name] for name in ("version", "threshold", "recall")}
    about = state.get("about", {})
    return {
        "strategy": state["strategy"],
        "judged_ms": state["now_ms"],
        "model": {
            **model,
            "since_ms": keeper["since_ms"],
            "review_threshold": about.get("review_threshold"),
        },
        "trial": trial
        and {
            "version": trial["candidate"]["version"],
            "kind": kind,
            "since_ms": trial["since_ms"],
        },
        "held": [
            {
                "part": part_name(held["part"], segments),
                "since_ms": held["since_ms"],
                "reason": held["reason"],
                "confirmed": held["o_sure"],
            }
            for held in state["hold"]["holds"]
        ],
        "errors": {name: state.get("errors", {}).get(name) for name in ("false_alarms", "missed")},
    }


def _position(after: str) -> tuple[int, str]:
    """Position in the decisions that `next` of an earlier answer names."""
    if not after:
        return 0, ""
    change, _, event_id = after.partition(".")
    # the database holds no number with more digits
    if not change.isdecimal() or len(change) > 18:
        raise HTTPException(422, "`after` is not a value that this endpoint has returned")
    return int(change), event_id


# ============= Application =============


def create_app(
    settings: Settings | None = None,
    engine: Engine | None = None,
    redis_client=None,
    page: Path = PAGE,
) -> FastAPI:
    """
    Build the review application.

    Parameters
    ----------
    settings : Settings or None
        Runtime settings.
    engine : Engine or None
        Decision log database; defaults to `DECISION_LOG_URL`.
    redis_client : redis.Redis or None
        Counters of the questions, and the rules for the consumer; defaults to `REDIS_URL`. The
        rest works without it.
    page : Path
        Folder with the built review screen; without it the API answers alone.
    """
    settings = settings or get_settings()
    dataset = settings.dataset
    engine = engine or connect(settings.decision_log_url.get_secret_value())
    if redis_client is None:
        from redis import Redis

        wait = {"socket_timeout": 1.0, "socket_connect_timeout": 1.0}
        redis_client = Redis.from_url(settings.redis_url, decode_responses=True, **wait)
    cap = float(load_config(settings.config_path("segment_hold.yaml"))["cap"])
    asks_again_at = dataset_config(dataset)["reviews"].get("groups", {}).get("ask_again_at")
    segments = Segmenter.from_config(dataset_config(dataset).data, feature_names(dataset)).names
    queue, log = ReviewQueue(engine, dataset), LiveLog(engine, dataset, segments)
    people = Accounts(engine)
    for verdict in VERDICTS:
        # present from the start; `increase()` does not see the first count of a new series
        REVIEWS_ANSWERED.labels(dataset=dataset, verdict=verdict)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_logging("reviews", settings.log_level)
        yield

    # FastAPI's documentation pages load scripts from elsewhere, which would run beside the cookie
    pages = {"docs_url": None, "redoc_url": None}
    app = FastAPI(title="DriftGuard reviews", version="4.0.0", lifespan=lifespan, **pages)
    require_token = token_check(settings.admin_token.get_secret_value())

    @app.middleware("http")
    async def protect(request: Request, call_next) -> Response:
        """Add the headers that keep other pages and caches out."""
        response = await call_next(request)
        for name, value in HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    def reader(request: Request, authorization: Annotated[str | None, Header()] = None) -> Caller:
        """Somebody who has signed in, or a script with the admin token."""
        if authorization is not None:
            require_token(authorization)
            return Caller(None, REVIEWER)
        session = people.session(request.cookies.get(COOKIE, ""), _now_ms())
        if session is None:
            raise HTTPException(401, "sign in first")
        return Caller(session.name, session.role)

    def reviewer(request: Request, caller: Annotated[Caller, Depends(reader)]) -> Caller:
        """A caller that may answer questions."""
        # browsers send the cookie along from every page of this host, whatever its port is
        origin = request.headers.get("origin")
        if caller.name and origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "this request comes from another page")
        if caller.role != REVIEWER:
            raise HTTPException(403, "only a reviewer answers questions")
        return caller

    protected = [Depends(reader)]

    @app.get("/healthz")
    def healthz() -> dict:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict:
        """Readiness probe: the decision log can be read."""
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1 FROM review_groups LIMIT 1"))
        except SQLAlchemyError as exc:
            raise HTTPException(503, f"decision log: {type(exc).__name__}") from exc
        return {"ready": True}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus metrics."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ----- session -----

    @app.post("/session")
    def sign_in(body: shapes.SignIn, request: Request, response: Response) -> shapes.SignedIn:
        """Sign in; the session is a cookie that no script can read."""
        try:
            token, session = people.sign_in(body.name, body.password.get_secret_value(), _now_ms())
        except RefusedError as exc:
            logger.warning("sign_in_refused")
            raise HTTPException(401, "wrong name or password") from exc
        except LockedError as exc:
            logger.warning("sign_in_locked")
            minutes = math.ceil(exc.wait_ms / MINUTE_MS)
            raise HTTPException(
                429,
                f"too many wrong passwords; try again in {minutes} min",
                headers={"Retry-After": str(math.ceil(exc.wait_ms / 1000))},
            ) from exc
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_MS // 1000,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
        logger.info("signed_in", account=session.name, role=session.role)
        return shapes.SignedIn(**vars(session))

    @app.get("/session")
    def session(request: Request) -> shapes.SignedIn:
        """Who is signed in."""
        found = people.session(request.cookies.get(COOKIE, ""), _now_ms())
        if found is None:
            raise HTTPException(401, "sign in first")
        return shapes.SignedIn(**vars(found))

    @app.delete("/session", status_code=204)
    def sign_out(request: Request, response: Response) -> None:
        """Sign out; it is no error if the session has ended already."""
        people.sign_out(request.cookies.get(COOKIE, ""))
        response.delete_cookie(COOKIE, httponly=True, samesite="strict")

    # ----- questions -----

    @app.get("/groups", dependencies=protected)
    def groups(limit: int = Query(50, ge=1, le=MAX_LISTED)) -> shapes.GroupList:
        """Groups of events that wait for a person, the oldest first."""
        waiting = [_group(row) for row in queue.waiting(limit)]
        return shapes.GroupList(dataset=dataset, waiting=queue.count(), groups=waiting)

    @app.get("/groups/{group_id}", dependencies=protected)
    def group(group_id: str) -> shapes.GroupDetail:
        """One group: what its events have in common, its questions, and what the system did."""
        try:
            row = queue.group(group_id)
        except KeyError as exc:
            raise HTTPException(404, "no such group") from exc
        state = log.load_state() or {}
        taken = log.taken(row["first_ms"] - LOOK_BACK_MS)
        # what is usual comes from the training of one model and says nothing about another one
        serving = state.get("keeper", {}).get("model", {}).get("version")
        about = state.get("about", {}) if serving == row["model_version"] else {}
        return shapes.GroupDetail(**_detail(row, about, taken), asks_again_at=asks_again_at)

    @app.post("/groups/{group_id}/answer")
    def answer(
        group_id: str, body: shapes.Answer, caller: Annotated[Caller, Depends(reviewer)]
    ) -> shapes.Answered:
        """Decide a group; a question keeps its first answer unless `change` is set."""
        try:
            name = caller.named(body.reviewer)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        verdict = VERDICTS[body.verdict]
        try:
            decided = queue.answer(group_id, verdict, body.question, name, _now_ms(), body.change)
        except KeyError as exc:
            raise HTTPException(404, "no such group") from exc
        except OutdatedError as exc:
            raise HTTPException(409, "the group has asked again; load it once more") from exc
        except AnsweredError as exc:
            raise HTTPException(409, "this question has its answer already") from exc
        REVIEWS_ANSWERED.labels(dataset=dataset, verdict=body.verdict).inc()
        logger.info("group_answered", group=group_id, verdict=body.verdict, decided=decided)
        return shapes.Answered(decided=decided)

    # ----- decisions -----

    @app.get("/decisions", dependencies=protected)
    def decisions(
        after: str = "", limit: int = Query(1000, ge=1, le=MAX_DECISIONS)
    ) -> shapes.OutcomeList:
        """
        Decisions in the order in which they were made, for systems that follow them.

        An event in review appears without a decision, and again once it has one.
        """
        rows, (change, event_id) = queue.changes(_position(after), limit)
        found = [_outcome(row) for row in rows]
        return shapes.OutcomeList(dataset=dataset, decisions=found, next=f"{change}.{event_id}")

    @app.get("/decisions/{event_id}", dependencies=protected)
    def decision(event_id: str) -> shapes.Outcome:
        """The decision about one event, and whether the model or a person made it."""
        try:
            return shapes.Outcome(**_outcome(queue.outcome(event_id)))
        except KeyError as exc:
            raise HTTPException(404, "the log has no decision for this event") from exc

    # ----- state of the system -----

    @app.get("/actions", dependencies=protected)
    def actions(since_ms: int = Query(0, ge=0)) -> shapes.ActionList:
        """What the retraining strategy and the segment hold did from a day on, with the reasons."""
        return shapes.ActionList(dataset=dataset, actions=log.taken(since_ms))

    @app.get("/status", dependencies=protected)
    def status() -> shapes.Status:
        """What serves, what is tried and held, how good the model is, and how much waits."""
        state, newest = log.load_state(), log.newest_event()
        known = {"strategy": None, "judged_ms": None, "model": None, "trial": None, "held": []}
        known["errors"] = {"false_alarms": None, "missed": None}
        if state is not None:
            known = _model_status(state, segments)
        asked = room = None
        try:
            asked, room = day_so_far(redis_client, dataset, (newest or 0) // DAY_MS, cap)
        except RedisError as exc:
            logger.warning("question_counters_unavailable", error=type(exc).__name__)
        return shapes.Status(
            dataset=dataset,
            newest_event_ms=newest,
            drift=log.drift_events(),
            questions={"waiting": queue.count(), "asked": asked, "room": room},
            **known,
        )

    # ----- rules -----

    tables = offline_tables(dataset)
    reviewed = dataset_config(dataset)["reviews"]
    shown = [*reviewed.get("groups", {}).get("columns", []), *reviewed["show"]]
    offline, named = OfflineStore(settings.offline_store_dir), named_values(dataset)

    def usual() -> dict[str, list[float]]:
        """Usual inputs of normal traffic for the model that serves, by name."""
        return (log.load_state() or {}).get("about", {}).get("usual", {})

    rules_config = load_config(settings.config_path("rules.yaml")).data
    book = RuleBook(engine, dataset, rules_config)
    app.include_router(
        rules_router(
            book,
            RuleRecords(engine, dataset, offline, tables, shown),
            rules_config,
            {name: named.get(name, {}) for held in tables.values() for name in held},
            usual,
            log.newest_event,
            lambda: book.publish(redis_client),
            reader,
            reviewer,
        )
    )

    # last, because it takes every path that is left
    if page.is_dir():
        app.mount("/", Page(directory=page, html=True))
    return app


def __getattr__(name: str):
    """Build the module-level `app` lazily so importing this module never needs settings."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
