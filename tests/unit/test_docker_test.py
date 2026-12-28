"""The Docker test run without Docker: its steps, its waiting, and what it says at the end."""

import importlib.util

import httpx
import pytest

from driftguard.common.settings import REPO_ROOT

pytestmark = pytest.mark.unit
PASSED = '<testcase classname="tests.integration.test_strategy" name="test_quiet"/>'
SKIPPED = """
<testcase classname="tests.e2e.test_drift_to_gate" name="test_shift">
<skipped message="needs RETRAIN_STRATEGY=drift_signals"/></testcase>"""
FAILED = """
<testcase classname="tests.integration.test_unknown_attacks" name="test_wait">
<failure message="AssertionError: 60 caught&#10;assert False"/></testcase>"""


def _script():
    spec = importlib.util.spec_from_file_location(
        "docker_test_script", REPO_ROOT / "scripts" / "docker_test.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def play(tmp_path):
    """Plays a run in which the commands do nothing but what the test says."""
    script = _script()

    def played(cases=PASSED, broken="", ready=lambda url: 200):
        asked, commands, waited = [], [], []

        def run(command, log, o_show=False):
            text = " ".join(command)
            commands.append(text)
            log.write_text("first line\nlast line\n")
            if "pytest" in text:
                (log.parent / "tests.xml").write_text(f"<testsuites>{cases}</testsuites>")
                return int("<failure" in cases)
            return int(bool(broken) and broken in text)

        def get(url, timeout):
            asked.append(url)
            return httpx.Response(ready(url), text="no champion")

        test = script.DockerTest(tmp_path, run=run, get=get, sleep=waited.append)
        return test.play(), script.summary(test), commands, waited

    return played


def test_a_run_starts_without_data_and_tests_a_stack_that_is_ready(play):
    o_ok, said, commands, _ = play(PASSED + SKIPPED)
    assert o_ok and "everything passed" in said and "1 passed, 1 skipped" in said
    order = ["down -v", "compose build", "up -d --wait", "bootstrap.py --source synthetic"]
    order += ["up -d --wait", "pytest", "compose logs", "compose ps"]
    assert len(commands) == len(order)
    assert all(part in command for part, command in zip(order, commands, strict=True))
    # every test that needs Docker, also the services that run on demand are removed first
    assert "integration or e2e" in commands[5] and "tests/integration tests/e2e" in commands[5]
    assert commands[0].count("--profile") == 2
    assert "test_shift\n    needs RETRAIN_STRATEGY=drift_signals" in said


def test_the_summary_names_a_failed_test_with_its_reason(play):
    o_ok, said, commands, _ = play(PASSED + FAILED)
    assert not o_ok and "FAILED" in said and "1 passed, 1 failed" in said
    assert "failed: test_unknown_attacks::test_wait\n    AssertionError: 60 caught\n" in said
    assert "compose logs" in commands[-2]


def test_a_step_that_fails_ends_the_run_but_not_the_logs(play):
    o_ok, said, commands, _ = play(broken="compose build")
    assert not o_ok and [c.split()[2] for c in commands[2:]] == ["logs", "ps"]
    assert "build        FAILED" in said and "exit code 1" in said and "    last line" in said
    assert "tests" not in said.split("logs:")[0]


def test_the_tests_wait_until_the_first_model_is_loaded(play):
    answers = iter([503, 200, 503, 200, 200, 200])
    o_ok, _, _, waited = play(ready=lambda url: next(answers))
    assert o_ok and waited == [2, 2]


def test_a_run_ends_when_a_service_never_gets_ready(play, monkeypatch):
    clock = iter(range(0, 100_000, 100))
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    o_ok, said, commands, _ = play(ready=lambda url: 503 if "8001" in url else 200)
    assert not o_ok and "serving answers 503: no champion" in said
    assert not any("pytest" in command for command in commands)
