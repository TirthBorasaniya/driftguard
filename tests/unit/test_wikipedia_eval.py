"""E11: no use of the future, whose reverts count, the reviews, the answers, the closed years."""

import copy
import importlib.util
import json

import httpx
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from driftguard.benchmark import revert_risk
from driftguard.benchmark import wikipedia_eval as e11
from driftguard.benchmark.recovery_metrics import quality
from driftguard.benchmark.replay import ReplayHost
from driftguard.benchmark.revert_risk import RevertRisk, Sample, compare_models, fetch
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.render import E11_QUESTIONS, RENDERERS, render_wikipedia
from driftguard.common.results import _json_default
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config
from driftguard.data.wikipedia import BOT, HOUR_MS, NOBODY, PERSON, EditArrays
from driftguard.recovery.quality import NORMAL
from driftguard.recovery.questions import Questions
from tests.unit.edits import edit_arrays
from tests.unit.streams import day_ms, shrink

pytestmark = pytest.mark.unit
CONFIG = load_config(REPO_ROOT / "configs" / "eval" / "e11.yaml")
ARMS = CONFIG["arms"]


@pytest.fixture(scope="module")
def config():
    data = copy.deepcopy(CONFIG.data)
    period = {"history": "2019-10-01", "first": "2020-01-01", "end": "2020-06-01"}
    data["stages"] = {"rehearsal": {**period, "read_until": "2020-06-01"}}
    data["metrics"] = {
        "min_rows_per_class": 20,
        "bootstrap": {"resamples": 200, "block_days": 7, "seed": 11},
    }
    data["near_threshold"]["policy"] = {"false_alarm_budget": 0.01, "review_budget": 0.05}
    data["revert_risk"] |= {"per_month": {"rehearsal": 30}, "first": {"rehearsal": "2020-01-01"}}
    data["seeds"] = [1, 2]
    return data


def _evaluation(config, edits):
    return shrink(e11.EditEvaluation(config, e11.Stage.of(config, "rehearsal"), edits))


@pytest.fixture(scope="module")
def edits():
    return edit_arrays("2019-10-01", "2020-06-01", break_date="2020-03-10")


@pytest.fixture(scope="module")
def evaluation(config, edits):
    return _evaluation(config, edits)


def _run(evaluation, arm, seed=1, **policy):
    policy = {**evaluation.policy, **policy}
    stream = evaluation.stream(seed)
    trainer = evaluation.trainer(stream, policy, seed)
    host, actions = evaluation.run(arm, policy, trainer, trainer.first())
    return host, actions, trainer


# ----- no use of the future -----


@pytest.mark.parametrize("arm", ARMS)
def test_no_strategy_uses_anything_from_the_future(config, evaluation, edits, arm):
    """
    Replace every edit after a cut-off, and every label that arrives after it. Scores, decisions,
    reviews, models, and actions before the cut-off have to stay the same.
    """
    cut_ms = day_ms("2020-04-15")
    after, late = edits.event_time >= cut_ms, edits.label_time > cut_ms
    rng = np.random.default_rng(9)
    x, time = edits.x.copy(), edits.event_time.copy()
    x[after] = rng.permutation(x[after])
    time[after] = np.sort(rng.integers(cut_ms, time[-1], after.sum()))
    label = np.where(late, 1 - edits.label, edits.label).astype(np.int8)
    by = np.where(label == 1, PERSON, NOBODY).astype(np.int8)
    changed = EditArrays(edits.features, x, label, time, time + 48 * HOUR_MS, by, edits.revision)

    results = [_run(one, arm) for one in (evaluation, _evaluation(config, changed))]
    (host, actions, trainer), (other, other_actions, other_trainer) = results
    before = slice(host.stream.start, int(np.argmax(after)))
    assert late[before].sum() > 300  # edits of the last two days, whose labels are different
    for name in ("score", "decision", "segment", "model"):
        np.testing.assert_array_equal(
            getattr(host.log, name)[before], getattr(other.log, name)[before]
        )
    np.testing.assert_array_equal(host.review[before], other.review[before])
    deployed = [[d for d in h.deployments if d.at_ms <= cut_ms] for h in (host, other)]
    assert deployed[0] == deployed[1]
    taken = [[a for a in log if a["at_ms"] <= cut_ms] for log in (actions, other_actions)]
    assert repr(taken[0]) == repr(taken[1])
    if arm != "static":
        assert host.trained_at[0] < cut_ms  # it did act on what it saw before the cut-off

    if arm == "drift_triggered":
        return  # its threshold follows another rule, so it has no reviews just below it
    n = len(deployed[0])
    limits = [e11.review_limits(h, t, 0.05) for h, t in ((host, trainer), (other, other_trainer))]
    np.testing.assert_array_equal(limits[0][:n], limits[1][:n])
    near = [e11.Near.of(h, own, 0.05) for h, own in zip((host, other), limits, strict=True)]
    np.testing.assert_array_equal(near[0].flagged[before], near[1].flagged[before])
    np.testing.assert_array_equal(near[0].review[before], near[1].review[before])
    assert near[0].review[before].any()


def test_the_strategy_sees_a_label_48_hours_after_the_edit(evaluation, edits):
    stream, now = evaluation.stream(1), day_ms("2020-02-01")
    known = stream.known(-1, now)
    assert edits.event_time[known].max() <= now - 48 * HOUR_MS
    assert len(known) == (edits.event_time <= now - 48 * HOUR_MS).sum()


# ----- whose reverts count -----


def test_edits_that_a_bot_reverted_are_left_out_of_the_main_result(evaluation, edits):
    host, *_ = _run(evaluation, "static")
    part = e11.without(host, edits.reverted_by == BOT)
    own = (edits.event_time >= day_ms("2020-01-01")) & (edits.reverted_by != BOT)
    n = len(part.stream.label)
    result = quality(part, part.stream.start, n, 0.01, 20)
    assert result["attack"] == (edits.reverted_by[own] == PERSON).sum()
    assert result["roc_auc"] == pytest.approx(roc_auc_score(edits.label[own], host.log.score[own]))
    # everything that the arm did stays
    assert part.deployments is host.deployments and n + (edits.reverted_by == BOT).sum() == len(
        edits.label
    )


# ----- reviews -----


def test_the_review_limit_lets_its_share_of_normal_edits_pass(evaluation, edits):
    host, _, trainer = _run(evaluation, "error_triggered", false_alarm_budget=0.01)
    limits = e11.review_limits(host, trainer, 0.05)
    thresholds = np.array([deployment.threshold for deployment in host.deployments])
    assert len(limits) > 1 and (limits < thresholds).all()
    near = e11.Near.of(host, limits, cap=0.05)
    first = near.flagged & (near.serving == 0) & (edits.event_time < day_ms("2020-03-01"))
    served = (edits.event_time >= day_ms("2020-01-01")) & (edits.event_time < day_ms("2020-03-01"))
    share = first[edits.label == NORMAL].sum() / (served & (edits.label == NORMAL)).sum()
    assert 0.02 < share < 0.06
    assert not (near.flagged & (host.log.decision == 1)).any()
    assert near.review.sum() <= near.flagged.sum()
    days = e11.per_day(host, near.review)
    wrong = (host.log.decision != edits.label)[host.stream.start :]
    assert days[:, 0].sum() == len(wrong) and days[:, 3].sum() == wrong.sum()
    assert days[:, 1].sum() == (near.review & (edits.label == 1)).sum()
    assert (days[:, 2] <= 0.05 * days[:, 0]).all()


def test_one_answer_counts_for_near_identical_edits(evaluation):
    edits = edit_arrays("2019-10-01", "2020-01-03")
    x, time, label = edits.x.copy(), edits.event_time.copy(), edits.label.copy()
    first = int(np.searchsorted(time, day_ms("2020-01-01")))
    own = np.arange(first, first + 6)
    time[own] = day_ms("2020-01-01") + np.array([0, 1, 2, 3, 4, 200]) * 60_000
    x[own] = x[first]
    x[own[4], edits.features.index("bytes_removed")] = 1e6  # not like the others
    label[own] = [1, 1, 0, 1, 0, 0]
    stream = e11.EditEvaluation(
        evaluation.config,
        evaluation.stage,
        EditArrays(edits.features, x, label, time, *[time] * 3),
    ).stream(1)
    host = ReplayHost(stream, None)
    flagged = np.zeros(len(label), dtype=bool)
    flagged[own] = True
    near = e11.Near(flagged, flagged, np.zeros(len(label), dtype=int))
    groups = dataset_config("wikipedia")["reviews"]["groups"]
    rule = Questions({**groups, "per_event": 1.0})
    # the first four share an answer and one of them is different; the last one comes too late
    assert e11.shared_answers(host, near, rule, edits.features) == {
        "decided": 6,
        "wrong": 1,
        "questions": 3,
    }


# ----- answers -----


def _difference(low, high, margin=None):
    return {"low": low, "high": high, "margin": margin}


@pytest.mark.parametrize(
    ("monthly", "never", "gain", "verdict"),
    [
        # as good as every month, better than never
        ((-0.004, 0.003), (0.02, 0.05), (0.02, 0.05), "passed"),
        # a loss that may be larger than the margin
        ((-0.012, 0.001), (0.02, 0.05), (0.02, 0.05), "failed"),
        # retraining every month gains something, and this strategy does not
        ((-0.004, 0.003), (-0.01, 0.01), (0.012, 0.03), "failed"),
        # nobody gains anything: nothing broke
        ((-0.004, 0.003), (-0.01, 0.01), (-0.01, 0.01), "not decided"),
        # differences that are clear and smaller than the margin do not count, in either direction
        ((-0.004, 0.003), (0.002, 0.008), (0.002, 0.008), "not decided"),
        ((-0.004, 0.003), (-0.009, -0.002), (-0.009, -0.002), "not decided"),
        # clearly more than the margin worse than never, whatever the others do
        ((-0.004, 0.003), (-0.03, -0.012), (-0.02, 0.01), "failed"),
    ],
)
def test_the_main_question_has_three_answers(monthly, never, gain, verdict):
    names = ("roc_auc", "recall_at_budget")
    against = {
        "keeps_up_with": {name: _difference(*monthly, margin=0.01) for name in names},
        "beats": {name: _difference(*never, margin=0.01) for name in names},
    }
    answer = e11.main_answer(against, {name: _difference(*gain, margin=0.01) for name in names})
    assert answer["verdict"] == verdict


def test_one_measure_can_win_and_the_other_must_not_lose():
    monthly = {name: _difference(-0.004, 0.003, margin=0.01) for name in e11.RANKING}
    gain = {name: _difference(0.02, 0.05, margin=0.01) for name in e11.RANKING}
    better, small = _difference(0.02, 0.05, margin=0.01), _difference(-0.02, -0.005, margin=0.01)
    lost = _difference(-0.05, -0.02, margin=0.01)
    for other, verdict in ((small, "passed"), (lost, "failed")):
        beats = dict(zip(e11.RANKING, (better, other), strict=True))
        answer = e11.main_answer({"keeps_up_with": monthly, "beats": beats}, gain)
        assert answer["verdict"] == verdict


def test_the_rehearsal_sees_nothing_of_the_test_years():
    rehearsal, test = (e11.Stage.of(CONFIG.data, name) for name in ("rehearsal", "test"))
    assert rehearsal.until_ms == rehearsal.end_ms == test.first_ms == day_ms("2021-01-01")
    assert rehearsal.history_ms == test.history_ms and rehearsal.years == [2020]
    # the last edits of the test have their 48 hours
    assert test.until_ms == test.end_ms + 2 * DAY_MS and test.years == list(range(2021, 2027))


def test_the_settings_are_those_of_the_live_stack():
    """What is new for this source is in its own config; everything else is shared."""
    e6 = load_config(REPO_ROOT / "configs" / "eval" / "e6.yaml")
    assert CONFIG["live_configs"] == e6["live_configs"] and CONFIG["margins"] == e6["margins"]
    assert CONFIG["metrics"]["bootstrap"] == e6["metrics"]["bootstrap"]
    flows, own = dataset_config("cicids2017"), dataset_config("wikipedia")
    strict = CONFIG["near_threshold"]["policy"]
    assert strict == {name: flows["policy"][name] for name in strict}
    assert "policy" not in own.data
    # the same rule with other columns; here it is only measured, so it is not switched on
    rules = [{**c["reviews"]["groups"], "columns": None} for c in (flows, own)]
    assert rules[0].pop("enabled") and rules[0] == rules[1]


# ----- the whole evaluation -----


def test_the_evaluation_answers_every_question(config, edits, monkeypatch):
    original = e11.EditEvaluation.__init__

    def small(self, *args):
        original(self, *args)
        shrink(self)

    monkeypatch.setattr(e11.EditEvaluation, "__init__", small)
    report = {"revisions": 90_000, "left_out": {"by a bot": 500, "page not known": 0}}
    metrics, sample = e11.run_e11(config, "rehearsal", workers=2, threads=1, edits=(edits, report))
    metrics = json.loads(json.dumps(metrics, default=_json_default, allow_nan=False))
    assert set(metrics["answers"]) == {
        "keeps_the_model_good",
        "hold_is_worth_it",
        "near_threshold_is_worth_it",
        "shared_answers_hold",
    }
    # the break makes the first model useless for temporary accounts
    assert metrics["answers"]["keeps_the_model_good"]["verdict"] == "passed"
    arms = metrics["arms"]["people"]
    assert arms["error_triggered"]["roc_auc"] > arms["static"]["roc_auc"] + 0.02
    assert set(metrics["arms"]) == {"people", "bots"}
    counted = metrics["enough"]
    assert (
        sum(month["people"] for month in counted["months"])
        == ((edits.reverted_by == PERSON) & (edits.event_time >= day_ms("2020-01-01"))).sum()
    )
    assert counted["bad_in_a_trial"]["share_with_enough"] == 1.0
    assert "temporary/desktop" in metrics["segments"]

    text = RENDERERS["e11_rehearsal"][1]({"metrics": metrics})
    assert text.startswith("**Rehearsal, not a result.**") and "Left out of 90,000" in text
    assert all(question in text for question in E11_QUESTIONS.values())
    assert "| passed | Against every month" in text and "by a bot: 500." in text
    metrics["stage"] = "test"
    text = RENDERERS["e11_wikipedia"][1]({"metrics": metrics})
    assert text.startswith("**Test on years that nobody had looked at, run once.**")

    one = {name: 0.5 for name in e11.RANKING}
    compared = {name: {"difference": 0.1, "low": 0.05, "high": 0.2} for name in e11.RANKING}
    part = {"edits": 10, "months": 5, "driftguard": one, "revert_risk": one}
    risk = {"metrics": {"all": {**part, "difference": compared}}}
    text = render_wikipedia({"e11_wikipedia": {"metrics": metrics}, "e11_revert_risk": risk})
    assert all(question in text for question in E11_QUESTIONS.values())
    assert "On the same 10 edits" in text and "+0.100 [+0.050, +0.200]" in text

    # five months with 30 edits of each kind, none of them reverted by a bot
    assert len(sample.label) == 300 and sample.label.sum() == 150
    assert (edits.reverted_by[sample.position] != BOT).all()
    assert sample.score.shape == (2, 300) and (sample.model >= 0).all()


# ----- Wikimedia's model -----


PLAN = {"url": "https://example.org/predict", "language": "el", "contact": "https://example.org/me"}


class Clock:
    """Time that passes only while somebody sleeps."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _service(answers):
    """A client whose requests get these answers in turn; also the requests and the clock."""
    seen, clock, answers = [], Clock(), iter(answers)

    def answer(request):
        seen.append((clock.now, request))
        status, content, headers = next(answers)
        return httpx.Response(status, json=content, headers=headers)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    plan = {**PLAN, "requests_per_second": 5}
    return RevertRisk(plan, client, clock.sleep, clock), seen, clock


def _risk(value):
    return 200, {"output": {"probabilities": {"true": value, "false": 1 - value}}}, {}


def test_the_service_is_asked_slowly_and_knows_who_asks():
    risk, seen, _ = _service([_risk(0.25), (404, {}, {}), _risk(0.75)])
    assert [risk.of(revision) for revision in (11, 12, 13)] == [0.25, None, 0.75]
    times = [at for at, _ in seen]
    assert (np.diff(times) >= 0.2 - 1e-9).all()
    request = seen[0][1]
    assert request.headers["User-Agent"] == "driftguard (https://example.org/me)"
    assert json.loads(request.content) == {"rev_id": 11, "lang": "el"}


def test_a_busy_service_is_left_alone_for_as_long_as_it_asks():
    risk, seen, clock = _service([(429, {}, {"Retry-After": "30"}), (503, {}, {}), _risk(0.5)])
    assert risk.of(1) == 0.5 and len(seen) == 3
    assert seen[1][0] >= 30 and clock.now < 40
    risk, *_ = _service([(500, {}, {})] * 6)
    with pytest.raises(RuntimeError, match="status 500"):
        risk.of(1)


def test_a_stopped_run_goes_on_where_it_was(tmp_path):
    path = tmp_path / "risk.jsonl"
    risk, seen, _ = _service([_risk(0.1), (500, {}, {})] + [(500, {}, {})] * 5)
    with pytest.raises(RuntimeError):
        fetch([1, 2, 3], risk, path)
    risk, seen, _ = _service([_risk(0.2), (404, {}, {})])
    assert fetch([1, 2, 3], risk, path) == {1: 0.1, 2: 0.2, 3: None}
    assert len(seen) == 2


def test_both_models_are_compared_on_the_same_edits(config, edits):
    sample = Sample.draw(edits, config["revert_risk"], "rehearsal")
    rng = np.random.default_rng(0)
    good, bad = sample.label + rng.normal(0, 0.3, 300), rng.normal(size=300)
    sample = sample.scored([bad, bad], [np.zeros(300, dtype=int)] * 2)
    risk = dict(zip(sample.revision.tolist(), good.tolist(), strict=True))
    risk[int(sample.revision[0])] = None
    metrics = {**config["metrics"], "min_rows_per_class": 10}
    result = compare_models(sample, risk, 0.01, metrics, newest_months=2)
    assert result["without_a_score"] == 1 and result["all"]["edits"] == 299
    assert result["all"]["months"] == 5 and result["newest"]["months"] == 2
    assert result["all"]["revert_risk"]["roc_auc"] > 0.95
    assert result["all"]["difference"]["roc_auc"]["verdict"] == "lower"
    assert revert_risk.RANKING == e11.RANKING
    text = RENDERERS["e11_revert_risk"][1]({"metrics": result})
    assert "All 5 months, ROC-AUC" in text and "Newest 2 months, recall" in text


def test_a_sample_survives_its_file(tmp_path, config, edits):
    sample = Sample.draw(edits, config["revert_risk"], "rehearsal")
    sample.save(tmp_path / "new" / "sample.npz")
    again = Sample.load(tmp_path / "new" / "sample.npz")
    np.testing.assert_array_equal(again.revision, sample.revision)


# ----- the closed years -----


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("eval_e11", REPO_ROOT / "scripts/eval_e11.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_results", lambda name: None)
    return module


def test_the_test_years_open_once_and_only_after_the_rehearsal(script, monkeypatch):
    used = script.digests(CONFIG)
    assert set(used) >= {"configs/recovery_policy.yaml", "configs/data/wikipedia.yaml"}
    rehearsal = {"git_sha": "abc", "metrics": {"configs": used}}
    codes = {"ls-files": 0, "diff": 0}
    monkeypatch.setattr(
        script, "git", lambda name, *rest: type("Done", (), {"returncode": codes[name]})
    )
    script.check_test(rehearsal, used, True)
    for arguments, problem in (
        ((rehearsal, used, False), "are closed"),
        ((None, used, True), "commit the result of the rehearsal"),
        ((rehearsal, {**used, "configs/model.yaml": "other"}, True), "a config has changed"),
    ):
        with pytest.raises(ValueError, match=problem):
            script.check_test(*arguments)
    codes["diff"] = 1
    with pytest.raises(ValueError, match="the code has changed"):
        script.check_test(rehearsal, used, True)
    codes.update({"diff": 0, "ls-files": 1})
    with pytest.raises(ValueError, match="commit the result of the rehearsal"):
        script.check_test(rehearsal, used, True)
    monkeypatch.setattr(script, "load_results", lambda name: {"run": name})
    with pytest.raises(ValueError, match="runs once"):
        script.check_test(rehearsal, used, True)
