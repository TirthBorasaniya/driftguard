"""Sends days with a synthetic break through the running stack and watches it recover."""

import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np

from driftguard.common.clock import DAY_MS, day_start
from driftguard.common.kafka import producer_config
from driftguard.common.metrics import scrape_metric
from driftguard.common.mlflow_client import CHALLENGER, CHAMPION
from driftguard.common.settings import Settings, get_settings
from driftguard.data.synthetic import synthetic_break
from driftguard.producer.labels import FLOW, PlanConfig
from driftguard.producer.replay import iter_messages

# ============= Constants =============

# first day of the scenario on a stack that has seen no event: after the synthetic stream
FIRST_DAY_MS = day_start(1_499_083_200_000) + DAY_MS
# part of a day's messages that is enough for every partition to have passed midnight
MORNING = 0.1
# normal events per day whose decision is looked up for the share of false alarms
SAMPLE = 100
# longest wait for the router to load a new model; it looks for one every few seconds
LOAD_S = 180.0
# longest wait for the decision on an event
DECIDE_S = 300.0


# ============= Scenario =============


class LiveBreak:
    """
    Plays the producer and the reviewers of a stack, one day of event time after the other.

    The first events of a day end the day before. The scenario then waits until the strategy has
    judged that day and the router has loaded what the strategy wants, sends the rest, and answers
    every open review with the true label. So a day takes seconds, and the services still meet it as
    they would in real time.

    Parameters
    ----------
    dataset : str
        Source that the stack serves; it needs a `protocol` feature.
    days, break_day, per_day : int
        Length of the scenario, the first day with new traffic, and the events of a day.
    say : callable
        Receives one line of text per event worth telling.
    timeout_s : float
        Longest wait for the verdict on a day; one on which a model is trained takes the longest.
    settings : Settings or None
        Addresses and the admin token.
    api : httpx.Client or None
        Client of the review API; by default one for `REVIEWS_URL`.
    send : callable or None
        Takes the (kind, event id, record) messages of part of a day; by default Kafka.
    loaded : callable or None
        `loaded(alias, version)` tells whether the router answers with that version; by default its
        metrics do.
    tag : str or None
        Makes the event ids of this run unique; random by default.
    """

    def __init__(
        self,
        dataset: str,
        days: int = 12,
        break_day: int = 4,
        per_day: int = 1500,
        say: Callable[[str], None] = print,
        timeout_s: float = 600.0,
        settings: Settings | None = None,
        api: httpx.Client | None = None,
        send: Callable[[list[tuple[str, str, dict]]], None] | None = None,
        loaded: Callable[[str, str], bool] | None = None,
        tag: str | None = None,
    ):
        self.dataset = dataset
        self.settings = settings or get_settings()
        self.say = say
        self.timeout_s = timeout_s
        self.api = api or httpx.Client(base_url=self.settings.reviews_url, timeout=30.0)
        token = self.settings.admin_token.get_secret_value()
        self.api.headers["Authorization"] = f"Bearer {token}"
        newest = self._get("/status")["newest_event_ms"]
        self.start_ms = FIRST_DAY_MS if newest is None else day_start(newest) + DAY_MS
        self.break_ms = self.start_ms + break_day * DAY_MS
        tag = tag or uuid.uuid4().hex[:8]
        self.frame = synthetic_break(
            dataset, days, break_day, per_day, self.start_ms, id_tag=f"-{tag}"
        )
        self.label_of = dict(
            zip(self.frame["event_id"], self.frame["label"].astype(int), strict=True)
        )
        self.told = 0
        self.loaded = loaded or self._loaded
        self.send = send
        if send is None:
            self._connect()
            self.send = self._produce

    def _connect(self) -> None:
        """Producer and serializers for the topics of the source."""
        from confluent_kafka import Producer

        from driftguard.data.serde import TopicSerde, registry_client

        client = registry_client(self.settings.schema_registry_url)
        self.flows = TopicSerde(client, "flows", self.dataset)
        self.labels = TopicSerde(client, "labels", self.dataset)
        bootstrap = self.settings.kafka_bootstrap_servers
        self.producer = Producer(producer_config(bootstrap, "live-break"))

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self.api.get(path, params=params)
        response.raise_for_status()
        return response.json()

    # ----- one day -----

    def _produce(self, messages: list[tuple[str, str, dict]]) -> None:
        for kind, event_id, record in messages:
            serde = self.flows if kind == FLOW else self.labels
            self.producer.produce(serde.topic, key=event_id.encode(), value=serde.serialize(record))
            self.producer.poll(0)
        if self.producer.flush(60):
            raise RuntimeError("Kafka did not take the messages of the scenario")

    def _wait(self, what: str, done: Callable[[], bool], timeout_s: float) -> None:
        """Poll until something is true; a service that restarts meanwhile is not an error."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if done():
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"{what} within {timeout_s:.0f} s")

    def _judged(self, day_ms: int) -> bool:
        return (self._get("/status")["judged_ms"] or 0) >= day_ms

    def _loaded(self, alias: str, version: str) -> bool:
        url, labels = f"{self.settings.serving_url}/metrics", {"alias": alias, "version": version}
        labels["dataset"] = self.dataset
        return scrape_metric(url, "driftguard_model_info", **labels) == 1.0

    def _serves(self) -> bool:
        """Whether the router has the model that should serve, and the one that runs in shadow."""
        status = self._get("/status")
        trial = status["trial"]
        return self.loaded(CHAMPION, status["model"]["version"]) and (
            trial is None or self.loaded(CHALLENGER, trial["version"])
        )

    def _answer_reviews(self) -> tuple[int, int]:
        """
        Answer every question as a reviewer who is right about the newest event of a group.

        Returns
        -------
        answers, decided : tuple of int
            Answers that were given, and the events that they decided.
        """
        answers = decided = 0
        while groups := self._get("/groups", limit=500)["groups"]:
            own = [group for group in groups if group["newest_event"] in self.label_of]
            for group in own:
                verdict = "attack" if self.label_of[group["newest_event"]] else "normal"
                body = {"verdict": verdict, "question": group["question"], "reviewer": "scenario"}
                response = self.api.post(f"/groups/{group['id']}/answer", json=body)
                if response.status_code == httpx.codes.CONFLICT:
                    continue  # the group has asked again and is listed once more
                answers += 1
                decided += response.raise_for_status().json()["decided"]
            if len(own) < len(groups):
                break  # events of somebody else are not ours to decide
        return answers, decided

    def false_alarms(self, day_ms: int) -> float:
        """Share of a sample of the day's normal events on which the model alarmed."""
        time_ms = self.frame["event_time"]
        own = self.frame[
            (time_ms >= day_ms) & (time_ms < day_ms + DAY_MS) & (self.frame["label"] == 0)
        ]
        alarms = []
        for event_id in own["event_id"].iloc[:: max(1, len(own) // SAMPLE)]:
            response = self.api.get(f"/decisions/{event_id}")
            if response.is_success:
                alarms.append(response.json()["model_decision"] == "attack")
        return float(np.mean(alarms)) if alarms else float("nan")

    def _tell(self) -> None:
        """Report the actions that were taken since the last report."""
        actions = self._get("/actions", since_ms=self.start_ms)["actions"]
        for action in actions[self.told :]:
            part = action["evidence"].get("part")
            subject = f" [{part}]" if part else ""
            self.say(f"  {action['kind']}{subject}: {action['reason']}")
        self.told = len(actions)

    # ----- run -----

    def run(self, disturb: Callable[[int], None] = lambda number: None) -> dict[str, Any]:
        """
        Play every day of the scenario.

        Parameters
        ----------
        disturb : callable
            Called with the number of the day, counted from the break, right after its first events
            were sent. Tests kill services here.

        Returns
        -------
        report : dict
            Actions of the strategy and of the hold, and per day, counted from the break, the false
            alarms, the answers, and the events that these decided (`reviews`).

        Raises
        ------
        TimeoutError
            If a service does not do its part in time. The message names it; the days after that
            could not go as planned.
        """
        plan = PlanConfig(label_delay_min=100, label_delay_max=400, seed=3)
        days: dict[int, list[tuple[str, str, dict]]] = {}
        for kind, event_id, record, clock_ms in iter_messages(self.frame, self.dataset, plan):
            days.setdefault(day_start(clock_ms), []).append((kind, event_id, record))
        report: dict[str, Any] = {"false_alarms": {}, "reviews": {}, "answers": {}}
        for day_ms, messages in sorted(days.items()):
            number = (day_ms - self.break_ms) // DAY_MS
            morning = max(1, int(MORNING * len(messages)))
            self.send(messages[:morning])
            disturb(number)
            # no label arrives on the first morning, so nothing says yet that the day before is over
            if day_ms > self.start_ms:
                self._wait(
                    f"orchestrator: no verdict on day {number - 1:+d}",
                    lambda d=day_ms: self._judged(d),
                    self.timeout_s,
                )
                # in real time the few seconds until then are nothing, here they are half a day
                self._wait("serving: the models were not loaded", self._serves, LOAD_S)
            self.send(messages[morning:])
            last = next(event_id for kind, event_id, _ in reversed(messages) if kind == FLOW)
            # a consumer that died holds its claims for up to two leases
            self._wait(
                f"consumer: no decision on the last event of day {number:+d}",
                lambda e=last: self._decided(e),
                DECIDE_S,
            )
            shared = self.false_alarms(day_ms)
            report["false_alarms"][number] = shared
            answers, report["reviews"][number] = self._answer_reviews()
            report["answers"][number] = answers
            self.say(
                f"day {number:+d}: {shared:.0%} of normal traffic raises an alarm, "
                f"{answers} answers decided {report['reviews'][number]} events in review"
            )
            self._tell()
        report["actions"] = self._get("/actions", since_ms=self.start_ms)["actions"]
        report["status"] = self._get("/status")
        return report

    def _decided(self, event_id: str) -> bool:
        return self.api.get(f"/decisions/{event_id}").is_success
