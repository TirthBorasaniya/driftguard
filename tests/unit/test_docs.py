"""The documents name only commands, files, services, and decisions that exist."""

import inspect
import json
import re
from datetime import date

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


def test_the_tests_that_the_readme_names_exist():
    named = re.findall(r"`(test_[a-z_]+)`", README)
    source = (REPO_ROOT / "tests" / "unit" / "test_recovery_replay.py").read_text()
    assert len(named) == 2 and all(f"def {name}(" in source for name in named)
