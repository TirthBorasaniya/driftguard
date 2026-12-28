"""Tests for the tables of the docs, which come from the results files."""

import json
import shutil
import subprocess
import sys

import pytest

from driftguard.common.render import README_BLOCKS, RENDERERS, render_block, render_readme
from driftguard.common.results import write_results
from driftguard.common.settings import REPO_ROOT

pytestmark = pytest.mark.unit

README = """intro
<!-- results:headline:start -->
<!-- results:headline:end -->
<!-- results:sample:start -->
stale
<!-- results:sample:end -->
<!-- results:unknown_thing:start -->
x
<!-- results:unknown_thing:end -->
"""


@pytest.fixture
def sample_results(tmp_path, monkeypatch):
    """Write `sample.json` and register a renderer for it."""
    renderer = ("make sample", lambda doc: f"| value | {doc['metrics']['value']} |")
    monkeypatch.setitem(RENDERERS, "sample", renderer)
    write_results("sample", {"value": 7}, None, notes="note", results_dir=tmp_path)


def test_missing_results_leave_every_block_empty(tmp_path):
    out = render_readme(README, tmp_path)
    assert out == (
        "intro\n"
        "<!-- results:headline:start -->\n<!-- results:headline:end -->\n"
        "<!-- results:sample:start -->\n<!-- results:sample:end -->\n"
        "<!-- results:unknown_thing:start -->\n<!-- results:unknown_thing:end -->\n"
    )
    assert "stale" not in out
    assert "not yet run" not in out.lower()


def test_empty_blocks_are_stable_without_results(tmp_path):
    once = render_readme(README, tmp_path)
    assert render_readme(once, tmp_path) == once


def test_render_is_idempotent(tmp_path, sample_results):
    once = render_readme(README, tmp_path)
    assert "| value | 7 |" in once
    assert render_readme(once, tmp_path) == once


def test_table_is_inserted_only_for_the_matching_results_file(tmp_path, sample_results):
    out = render_readme(README, tmp_path)
    assert "| value | 7 |" in out
    assert "<!-- results:headline:start -->\n<!-- results:headline:end -->" in out
    assert "<!-- results:unknown_thing:start -->\n<!-- results:unknown_thing:end -->" in out


def test_removed_results_file_clears_its_table(tmp_path, sample_results):
    filled = render_readme(README, tmp_path)
    (tmp_path / "sample.json").unlink()
    cleared = render_readme(filled, tmp_path)
    assert "| value | 7 |" not in cleared
    assert "<!-- results:sample:start -->\n<!-- results:sample:end -->" in cleared


def test_check_passes_when_no_results_are_present(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(render_readme(README, tmp_path))
    results = tmp_path / "results"
    results.mkdir()
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "render_results.py"),
        "--check",
        str(readme),
        "--results-dir",
        str(results),
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


def test_check_fails_on_a_stale_table(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README)
    results = tmp_path / "results"
    results.mkdir()
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "render_results.py"),
        "--check",
        str(readme),
        "--results-dir",
        str(results),
    ]
    assert subprocess.run(command, capture_output=True, text=True, check=False).returncode == 1


@pytest.mark.parametrize("name", ["README.md", "docs/results.md", "docs/wikipedia-edits.md"])
def test_the_committed_documents_match_the_committed_results(name):
    text = (REPO_ROOT / name).read_text()
    assert "not yet run" not in text.lower()
    assert render_readme(text, REPO_ROOT / "results") == text


def test_a_document_that_does_not_exist_is_no_silent_success(tmp_path):
    command = [sys.executable, str(REPO_ROOT / "scripts" / "render_results.py"), "--check"]
    done = subprocess.run([*command, str(tmp_path / "gone.md")], capture_output=True, text=True)
    assert done.returncode != 0


# ----- blocks of the README -----


def _committed(name):
    return json.loads((REPO_ROOT / "results" / f"{name}.json").read_text())["metrics"]


def test_the_summary_says_what_the_results_files_hold():
    text = render_block("summary", REPO_ROOT / "results")
    report = _committed("e6_recovery")["periods"]["report"]
    for arm in ("error_triggered", "static", "monthly"):
        for value in ("roc_auc", "recall_at_budget"):
            assert f"{report['arms'][arm][value]:.3f}" in text
    events = report["hold"]["variants"]["0.05"]["real_years"]["events"]
    assert f"{events / 1e6:.1f} million events" in text
    right = _committed("e7_injected_breaks")["causes"]["all"]["first"]["right"]
    assert f"**{right['value']:.0%}**" in text and f"of {right['n']} injected breaks" in text
    assert "It is switched off" in text and "the days on which the rule was made" in text


def test_the_review_table_names_the_strategy_of_every_row():
    rows = render_block("reviews", REPO_ROOT / "results").splitlines()[2:5]
    e6, later, e8 = (_committed(n) for n in ("e6_recovery", "e8_diagnostic", "e8_default_strategy"))
    variants = (
        (e6["periods"]["report"]["hold"]["variants"], "real_years"),
        (later["hold"]["variants"], "real_years"),
        (e8["variants"], "injected"),
    )
    for row, (found, period), who in zip(
        rows, variants, ("Recovery", "Default", "Default"), strict=True
    ):
        shares = [
            f"{found[name][period]['review_yield']:.0%}" for name in ("0.05", "nearest_threshold")
        ]
        assert row.startswith(f"| {who}") and row.endswith(f"| {shares[0]} | {shares[1]} |")


def test_the_replay_after_the_fix_is_marked_as_a_diagnostic():
    text = render_block("strategies", REPO_ROOT / "results")
    (row,) = (line for line in text.splitlines() if "after the fix" in line)
    assert "(diagnostic)" in row


@pytest.mark.parametrize("block", README_BLOCKS)
def test_a_block_is_empty_if_one_of_its_results_is_missing(tmp_path, block):
    names, _ = README_BLOCKS[block]
    committed = [REPO_ROOT / "results" / f"{name}.json" for name in names]
    if not all(path.exists() for path in committed):  # a run that is still to come
        assert render_block(block, REPO_ROOT / "results") == ""
        return
    for path in committed:
        shutil.copyfile(path, tmp_path / path.name)
    text = render_block(block, tmp_path)
    assert text and all(f"`results/{name}.json`" in text for name in names)
    (tmp_path / f"{names[-1]}.json").unlink()
    assert render_block(block, tmp_path) == ""
