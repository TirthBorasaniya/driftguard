"""The documents name only commands, files, services, and decisions that exist."""

import inspect
import json
import re
from datetime import date, datetime

import pytest
import yaml

from driftguard.benchmark.live_break import LiveBreak
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT

pytestmark = pytest.mark.unit
README = (REPO_ROOT / "README.md").read_text()
DOCUMENTS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
FOLDERS = ("src", "docs", "configs", "scripts", "tests", "results", "web", "deploy", "docker")
# files that a run writes, so a checkout does not have them
WRITTEN = {"results/promotions.jsonl", "configs/data/cicids2017_gx_bounds.json"}


def _code(text):
    """Contents of the code blocks and code spans of a document."""
    blocks = re.findall(r"```(?:bash|text)?\n(.*?)```", text, re.S)
    return [*blocks, *re.findall(r"`([^`]+)`", re.sub(r"```.*?```", "", text, flags=re.S))]


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_every_command_and_file_exists(path):
    text = path.read_text()
    makefile = (REPO_ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^([a-z0-9-]+):", makefile, re.M))
    for code in _code(text):
        for target in re.findall(r"(?:^|&& |\|\| |\n)make ([a-z0-9-]+)", code):
            assert target in targets, f"make {target}"
        for name in re.findall(rf"(?:^|\s)((?:{'|'.join(FOLDERS)})/[\w./-]*\w)", code):
            assert name in WRITTEN or (REPO_ROOT / name).exists(), name
    links = re.findall(r"\]\(([^)#]+)|(?:src|srcset)=\"([^\"]+)\"", text)
    for link in filter(None, (found for pair in links for found in pair)):
        assert link.startswith("https://") or (path.parent / link).exists(), link


def test_every_decision_that_is_named_exists():
    known = set(re.findall(r"^## (D-\d{3}):", (REPO_ROOT / "DECISIONS.md").read_text(), re.M))
    for path in DOCUMENTS:
        assert set(re.findall(r"D-\d{3}", path.read_text())) <= known, path.name


def test_the_readme_lists_every_service_with_its_port():
    services = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())["services"]
    listed = {}
    for name, note, port in re.findall(
        r"^\| `([a-z-]+)`( \(on demand\))? \|.*\| ([^|]+) \|$", README, re.M
    ):
        listed[name] = (bool(note), port)
    expected = {}
    for name, service in services.items():
        ports = [published.split(":")[1] for published in service.get("ports", [])]
        expected[name] = ("profiles" in service, ", ".join(ports) or "not published")
        assert all(published.startswith("127.0.0.1:") for published in service.get("ports", []))
    assert listed == expected
    always = sum(not on_demand for on_demand, _ in expected.values())
    assert f"The stack has {always} services. Two more run on demand." in README
    assert len(expected) - always == 2


def test_the_numbers_in_the_text_are_those_of_the_results_and_the_settings():
    """Tables are rendered from the results files; these few numbers stand in sentences."""
    report = json.loads((REPO_ROOT / "results" / "e6_recovery.json").read_text())["metrics"]
    report = report["periods"]["report"]
    served = report["arms"]["error_triggered"]["roc_auc"]
    assert f"The ROC-AUC of {served:.3f} comes from before this fix" in README
    delay = load_config(REPO_ROOT / "configs" / "eval" / "e6.yaml")["label_delay"]
    assert f"{delay['min']:,} to {delay['max']:,} events" in README
    days = date(report["years"][-1] + 1, 1, 1) - date(report["years"][0], 1, 1)
    per_day = report["hold"]["variants"]["0.05"]["real_years"]["events"] / days.days
    assert "half a day to a little more than two days" in README.replace("\n  ", " ")
    assert round(delay["min"] / per_day, 1) == 0.5 and 2 < delay["max"] / per_day < 2.5
    policy = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml")
    assert f"stays in shadow for {policy['probation_days']} days" in README
    cap = load_config(REPO_ROOT / "configs" / "segment_hold.yaml")["cap"]
    assert f"at most {cap:.0%} of a day" in README
    burst = inspect.signature(LiveBreak.burst).parameters["size"].default
    assert f"burst of {burst:,} similar attacks" in README


def test_the_sentences_about_the_untouched_test_say_what_its_results_say():
    report = json.loads((REPO_ROOT / "results" / "e11_wikipedia.json").read_text())["metrics"]
    arms, against = report["arms"]["people"], report["against"]["people"]
    ours, monthly, never = (arms[name] for name in ("error_triggered", "monthly", "static"))
    ranks = {name: items["roc_auc"]["difference"] for name, items in against.items()}
    gained, margin = report["gain_of_monthly"]["roc_auc"]["difference"], 0.01
    assert against["static"]["roc_auc"]["margin"] == margin
    hold, nearest = (
        report["hold"]["variants"][name]["edits"] for name in ("0.05", "nearest_threshold")
    )
    near, shared = report["near_threshold"], report["shared_answers"]
    first, end = (date.fromisoformat(report["period"][name]) for name in ("first", "end"))
    avoided = f"{near['errors_avoided'] / near['errors']:.0%} of all wrong decisions"
    avoided += f" for {near['reviews'] / (end - first).days:.0f} reviews a day"

    def autumn(arm, name):
        months = report["per_month"][arm]
        return [month[name] for month in months if "2025-10" <= month["period"] <= "2026-01"]

    def caught(arm):
        found = autumn(arm, "recall")
        return f"{min(found):.0%} to {max(found):.0%}"

    begin, stop = (
        datetime.fromisoformat(f"{day}T00:00:00+00:00").timestamp() * 1000
        for day in ("2025-10-01", "2026-02-01")
    )
    then = [action for action in report["actions"] if begin <= action["at_ms"] < stop]
    refused = [action["reason"] for action in then if action["kind"] == "refuse"]
    assert not [action for action in then if action["kind"] == "promote"]
    assert (len(refused), sum("wrong decisions" in reason for reason in refused)) == (10, 9)
    newest = {arm: report["per_year"][arm][-1] for arm in ("static", "monthly", "error_triggered")}
    assert {year["period"] for year in newest.values()} == {"2026"}
    rank = {arm: f"{year['roc_auc']:.3f}" for arm, year in newest.items()}
    assert rank["monthly"] == rank["error_triggered"]
    in_2025 = {
        arm: f"{next(y['recall'] for y in years if y['period'] == '2025'):.1%}"
        for arm, years in report["per_year"].items()
    }
    target = load_config(REPO_ROOT / "configs" / "model.yaml")["target_recall"]
    risk = json.loads((REPO_ROOT / "results" / "e11_revert_risk.json").read_text())["metrics"]
    sampled = [
        [month["roc_auc"] for month in report["per_month"][arm] if month["period"] >= "2023-01"]
        for arm in ("error_triggered", "static")
    ]
    assert {len(months) for months in sampled} == {risk["all"]["months"]}
    assert risk["edits"] == 2 * 400 * risk["all"]["months"]
    by_retraining = sum(sampled[0]) / len(sampled[0]) - sum(sampled[1]) / len(sampled[1])
    for name in ("roc_auc", "recall_at_budget"):
        lead, newest_lead = (risk[part]["difference"][name] for part in ("all", "newest"))
        assert (lead["verdict"], newest_lead["verdict"]) == ("higher", "higher")
        assert newest_lead["difference"] >= lead["difference"]
    policy, drift = arms["policy"], arms["drift_triggered"]
    said = {
        "README.md": [
            f"gained {gained:.3f} in ROC-AUC and the default strategy {ranks['static']:.3f}, and "
            f"only a gain above {margin} counts",
            f"The {ours['trainings']:.0f} trainings of the default",
            f"{hold['review_yield']:.0%} of its reviews found a wrong decision, and "
            f"{nearest['review_yield']:.0%} of as many reviews nearest the threshold",
            f"{hold['review_yield']:.0%} for the hold and {nearest['review_yield']:.0%} nearest",
            f"They avoid {avoided}",
            f"caught only {caught('monthly')} of the bad edits for four months",
            f"caught {caught('error_triggered')}, and the model that was never retrained "
            f"{caught('static')}",
            f"at 1% false alarms it finds {ours['recall_at_budget']:.0%} of the bad edits",
            f"never retrained ranks only {by_retraining:.3f} below the default",
        ],
        "docs/results.md": [
            f"It ranks {-ranks['monthly']:.4f} lower",
            f"a ROC-AUC of {rank['static']} in 2026, against {rank['monthly']} for both others",
            f"its {ours['trainings']:.0f} trainings and {ours['model_changes']:.0f} model changes",
            f"trained {policy['trainings']:.0f} times and ranks {ranks['policy']:.4f} below",
            f"reviews only {hold['review_share']:.2%} of the edits and avoids "
            f"{hold['errors_avoided'] / hold['errors']:.1%} of the wrong decisions",
            f"{near['review_yield']:.0%} of them find a wrong decision. They avoid {avoided}",
            f"decides {shared['share_wrong']:.2%} of the edits wrongly",
            f"save only {1 - shared['questions'] / shared['decided']:.0%} of the answers",
            f"{ours['false_alarm_rate']:.2%} with the default, {never['false_alarm_rate']:.2%} "
            f"without retraining, and {monthly['false_alarm_rate']:.2%} with monthly retraining",
            f"catches only {caught('monthly')} of the bad edits",
            f"at most {max(autumn('monthly', 'false_alarm_rate')):.2%} of the normal edits",
            f"The default catches {caught('error_triggered')} in these months",
            f"never retrained catches {caught('static')}",
            f"with it catches {in_2025['monthly_gated']}, the one without it {in_2025['monthly']}",
            f"raises an alarm on {drift['false_alarm_rate']:.0%} of the normal edits",
            f"to catch {target:.0%} of the bad edits that it holds out",
            f"never retrained ranks only {by_retraining:.3f} below the default",
        ],
        "DECISIONS.md": [
            f"({hold['net_per_1000_events']:+.2f} wrong decisions avoided per 1,000 edits",
            f"are worth more ({nearest['net_per_1000_events']:+.2f})",
            f"are worth theirs ({near['net_per_1000_events']:+.2f})",
            f"decides {shared['share_wrong']:.2%} of them wrongly",
            f"{policy['trainings']:.0f} instead of {ours['trainings']:.0f} trainings for a ROC-AUC "
            f"that is {ranks['policy']:.4f} lower",
        ],
    }
    for name, sentences in said.items():
        text = " ".join((REPO_ROOT / name).read_text().split())
        for sentence in sentences:
            assert sentence in text, f"{name}: {sentence}"


def test_the_strategy_of_the_kubernetes_chart_did_worst_of_those_that_retrain():
    flows, edits = (
        json.loads((REPO_ROOT / "results" / f"{name}.json").read_text())["metrics"]
        for name in ("e6_recovery", "e11_wikipedia")
    )
    edits, decisions = edits["arms"]["people"], (REPO_ROOT / "DECISIONS.md").read_text()
    pairs = []
    for arms in (flows["periods"]["report"]["arms"], edits):
        for measure in ("roc_auc", "recall_at_budget"):
            found = {name: arm[measure] for name, arm in arms.items() if name != "static"}
            assert min(found, key=found.get) == "drift_triggered"
        pairs.append([arms[name]["roc_auc"] for name in ("drift_triggered", "error_triggered")])
    assert "(E6: ROC-AUC {:.3f}, the default {:.3f})".format(*pairs[0]) in decisions
    alarms = edits["drift_triggered"]["false_alarm_rate"]
    said = "(E11: {:.3f} and {:.3f}, with an alarm on {:.0%} of the normal edits)"
    assert said.format(*pairs[1], alarms) in decisions


def test_what_the_docs_say_about_groups_on_two_sources_is_in_their_results():
    flows, edits = (
        json.loads((REPO_ROOT / "results" / f"{name}.json").read_text())["metrics"]
        for name in ("e10_review_groups", "e11_wikipedia")
    )
    way, shared = flows["ways"][flows["in_use"]], edits["shared_answers"]
    covers = way["events_per_question"], shared["decided"] / shared["questions"]
    wrong = way["wrong"]["value"], shared["share_wrong"]
    table = (REPO_ROOT / "docs" / "review-groups.md").read_text()
    assert "| {:.1f} | {:.1f} |".format(*covers) in table
    assert f"at most {flows['most_wrong']:.1%} allowed | {wrong[0]:.2%} | {wrong[1]:.2%} |" in table
    said = "decides {:.2%} of the events wrongly on CICIDS2017 (E10) and {:.2%} on Wikipedia edits"
    assert said.format(*wrong) in (REPO_ROOT / "DECISIONS.md").read_text()


def test_the_limits_of_rules_in_the_text_are_those_of_the_settings():
    rules = load_config(REPO_ROOT / "configs" / "rules.yaml")
    past, silent, ends = rules["past_days"], rules["silent"], rules["ends"]
    *smaller, largest = (f"{share:.0%}" for share in rules["shares"])
    shares = f"{', '.join(smaller)}, or {largest} of its hits"
    alone, wrong = f"{rules['alone']:.0%}", f"{ends['wrong']:.0%}"
    said = {
        "README.md": [
            f"over up to {past['most']} past days",
            f"It decides {shares}",
            f"up to {alone} after {silent['days']} silent days",
            f"After {ends['days']} days",
            f"A person sees only {rules['sample']:.0%} of what it decides",
        ],
        "docs/runbook.md": [
            f"{past['default']} by default and {past['most']} at most",
            f"It decides {shares}",
            f"For up to {alone} one reviewer, if it was silent for {silent['days']} days and "
            f"at most {silent['wrong']:.0%} of at least {silent['known']} known hits were wrong",
            f"after {ends['days']} days, or when more than {wrong} of its last {ends['last']} hits",
            f"another {ends['days']} days",
            f"For {rules['sample']:.0%} of the events that it decides",
        ],
        "docs/architecture.md": [
            f"{rules['sample']:.0%} of the events that rules call normal",
            f"or {ends['days']} days after somebody has last switched it to silent",
            f"more than {wrong} of its newest known hits",
        ],
    }
    for name, sentences in said.items():
        text = " ".join((REPO_ROOT / name).read_text().split())
        for sentence in sentences:
            assert sentence in text, f"{name}: {sentence}"


def test_the_tests_that_the_readme_names_exist():
    named = re.findall(r"`(test_[a-z_]+)`", README)
    source = (REPO_ROOT / "tests" / "unit" / "test_recovery_replay.py").read_text()
    assert len(named) == 2 and all(f"def {name}(" in source for name in named)
