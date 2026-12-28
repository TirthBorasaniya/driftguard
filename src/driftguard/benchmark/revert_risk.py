"""Wikimedia's own model on a sample of the edits that DriftGuard has scored."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np

from driftguard.benchmark.recovery_metrics import ArmRun, compare, measure
from driftguard.data.wikipedia import NOBODY, PERSON, EditArrays

# ============= Constants =============

ATTEMPTS, TIMEOUT_S = 6, 30.0
RANKING = ("roc_auc", "recall_at_budget")


# ============= Sample =============


@dataclass(frozen=True)
class Sample:
    """
    Some edits of every month, that people reverted and that nobody reverted, in time order.

    Attributes
    ----------
    position, revision, event_time, label : np.ndarray
        Place among all edits, revision id, moment, and 1 for a reverted edit, shape (n,).
    score, model : np.ndarray
        Scores of the default strategy and the number of the model that gave each of them, one row
        per seed, shape (seeds, n).
    """

    position: np.ndarray
    revision: np.ndarray
    event_time: np.ndarray
    label: np.ndarray
    score: np.ndarray
    model: np.ndarray

    @classmethod
    def draw(cls, edits: EditArrays, plan: dict[str, Any], stage: str) -> "Sample":
        """
        Draw the same number of both kinds from every month; all of them where there are fewer.

        Parameters
        ----------
        edits : EditArrays
            Edits of a stage.
        plan : dict
            `revert_risk` block of `configs/eval/e11.yaml`.
        stage : str
            Stage whose size and first month apply.
        """
        rng, most = np.random.default_rng(int(plan["seed"])), int(plan["per_month"][stage])
        month = edits.event_time.astype("datetime64[ms]").astype("datetime64[M]")
        chosen = []
        for name in np.unique(month[month >= np.datetime64(str(plan["first"][stage]), "M")]):
            for who in (NOBODY, PERSON):
                own = np.flatnonzero((month == name) & (edits.reverted_by == who))
                chosen.append(rng.choice(own, min(most, len(own)), replace=False))
        own = np.sort(np.concatenate(chosen))
        empty = np.empty((0, len(own)))
        parts = edits.revision[own], edits.event_time[own], edits.label[own]
        return cls(own, *parts, empty, empty)

    def scored(self, score: Sequence[np.ndarray], model: Sequence[np.ndarray]) -> "Sample":
        """The same edits with the scores of every seed."""
        return replace(self, score=np.stack(score), model=np.stack(model))

    def save(self, path: Path) -> None:
        """Keep it outside of the repository; the results hold no single edits."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> "Sample":
        """Read what `save` has written."""
        with np.load(path) as saved:
            return cls(**{f.name: saved[f.name] for f in fields(cls)})

    def take(self, own: np.ndarray) -> "Sample":
        """Some of the edits."""
        return Sample(*(getattr(self, f.name)[..., own] for f in fields(self)))


# ============= Scores =============


class RevertRisk:
    """
    Asks Wikimedia's public service for the revert risk of single edits, one request at a time.

    Parameters
    ----------
    plan : dict
        `revert_risk` block of `configs/eval/e11.yaml`: address, language, contact, and speed.
    client : httpx.Client or None
        Client to use instead of a new one (tests).
    sleep, clock : callable
        Stand-ins for `time.sleep` and `time.monotonic` (tests).
    """

    def __init__(
        self,
        plan: dict[str, Any],
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.url, self.language = str(plan["url"]), str(plan["language"])
        self.pause_s = 1.0 / float(plan["requests_per_second"])
        # Wikimedia asks every script to say who runs it
        agent = f"driftguard ({plan['contact']})"
        self.client = client or httpx.Client(timeout=TIMEOUT_S)
        self.client.headers["User-Agent"] = agent
        self.sleep, self.clock = sleep, clock
        self._next = clock()

    def of(self, revision: int) -> float | None:
        """
        Probability that this edit is reverted; None if the service does not know the edit.

        Raises
        ------
        RuntimeError
            If the service refuses or fails again and again.
        """
        problem = ""
        for attempt in range(ATTEMPTS):
            self.sleep(max(self._next - self.clock(), 0))
            self._next = self.clock() + self.pause_s
            try:
                answer = self.client.post(
                    self.url, json={"rev_id": int(revision), "lang": self.language}
                )
            except httpx.TransportError as exc:
                problem = type(exc).__name__
            else:
                if answer.is_success:
                    return float(answer.json()["output"]["probabilities"]["true"])
                if answer.status_code in (400, 404, 422):
                    return None
                problem = f"status {answer.status_code}"
                if answer.status_code == 429:
                    self.sleep(float(answer.headers.get("Retry-After") or 60))
                    continue
            self.sleep(2.0**attempt)
        raise RuntimeError(f"no score for revision {revision}: {problem}")


def fetch(
    revisions: Sequence[int],
    risk: RevertRisk,
    path: Path,
    say: Callable[[str], None] = lambda text: None,
) -> dict[int, float | None]:
    """
    Scores of these edits, from a file as far as it has them.

    Every answer is written down at once, so a run that was stopped goes on where it was.
    """
    known: dict[int, float | None] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            known[entry["revision"]] = entry["risk"]
    missing = [int(revision) for revision in revisions if int(revision) not in known]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for number, revision in enumerate(missing, 1):
            known[revision] = risk.of(revision)
            out.write(json.dumps({"revision": revision, "risk": known[revision]}) + "\n")
            out.flush()
            if number % 500 == 0:
                say(f"{number:,} of {len(missing):,} scores")
    return known


# ============= Comparison =============


def _runs(
    sample: Sample, score: np.ndarray, model: np.ndarray, budget: float, metrics: dict[str, Any]
) -> list[ArmRun]:
    """Monthly measures of these scores, one run per row."""
    n = len(sample.label)
    stream = SimpleNamespace(label=sample.label, event_time=sample.event_time, start=0)
    first, last = (int(str(np.datetime64(int(at), "ms"))[:4]) for at in sample.event_time[[0, -1]])
    out = []
    for seed, (own, served) in enumerate(zip(score, model, strict=True)):
        host = SimpleNamespace(
            stream=stream,
            log=SimpleNamespace(model=served, score=own, decision=np.zeros(n, dtype=np.int8)),
            review=np.zeros(n, dtype=bool),
            used=np.zeros(n, dtype=bool),
            deployments=[],
            trained_at=[],
        )
        out.append(measure(host, "", seed, list(range(first, last + 1)), budget, metrics))
    return out


def compare_models(
    sample: Sample,
    risk: dict[int, float | None],
    budget: float,
    metrics: dict[str, Any],
    newest_months: int,
) -> dict[str, Any]:
    """
    Both models on the same edits: ROC-AUC and recall at the budget, averaged over months.

    Parameters
    ----------
    sample : Sample
        Edits with the scores of the default strategy.
    risk : dict
        Scores of Wikimedia's model by revision; edits without one are left out for both.
    budget : float
        False-alarm budget at which recall is measured.
    metrics : dict
        `metrics` block of the evaluation config.
    newest_months : int
        Months at the end that are reported apart, because the service looks up what an author has
        done until today.

    Returns
    -------
    comparison : dict
        Counts, and for `all` and `newest` months both models and their difference.
    """
    theirs = np.array(
        [np.nan if (v := risk.get(int(r))) is None else v for r in sample.revision], dtype=float
    )
    known = np.flatnonzero(~np.isnan(theirs))
    out: dict[str, Any] = {"edits": len(sample.revision), "without_a_score": len(theirs)}
    out["without_a_score"] -= len(known)
    month = sample.event_time.astype("datetime64[ms]").astype("datetime64[M]")
    newest = known[month[known] > month.max() - newest_months]
    for name, own in (("all", known), ("newest", newest)):
        part, values = sample.take(own), theirs[own]
        seeds = len(part.score)
        ours = _runs(part, part.score, part.model, budget, metrics)
        alike = np.zeros_like(part.model)
        others = _runs(part, np.tile(values, (seeds, 1)), alike, budget, metrics)
        seed = int(metrics["bootstrap"]["seed"])
        out[name] = {
            "edits": len(own),
            "bad": int(part.label.sum()),
            "months": len(ours[0].months),
            "driftguard": {n: float(np.mean([run.mean(n) for run in ours])) for n in RANKING},
            "revert_risk": {n: float(others[0].mean(n)) for n in RANKING},
            "difference": {n: compare(ours, others, n, seed) for n in RANKING},
        }
    return out
