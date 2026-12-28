"""Start the stack without any data, run every test that needs it, and keep the logs."""

import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

from driftguard.common.settings import REPO_ROOT, Settings

# ============= Constants =============

COMPOSE = ["docker", "compose"]
# also the services that run on demand, and the volumes with everything that was stored
CLEAN = [*COMPOSE, "--profile", "replay", "--profile", "tools", "down", "-v"]
# returns once every service has passed its health check
START = [*COMPOSE, "up", "-d", "--wait"]
FIRST_MODEL = [*COMPOSE, "run", "--rm", "bootstrap", "python", "scripts/bootstrap.py"]
FIRST_MODEL += ["--source", "synthetic"]
TESTS = [sys.executable, "-m", "pytest", "-v", "-m", "integration or e2e"]
TESTS += ["tests/integration", "tests/e2e"]
# what to keep of the services, by file name
SERVICES = {
    "services.log": [*COMPOSE, "logs", "--no-color", "--timestamps"],
    "services.txt": [*COMPOSE, "ps", "--all"],
}
# services whose health check says less than `/readyz`: a model is loaded, the log can be read
READY = {name: Settings.model_fields[f"{name}_url"].default for name in ("serving", "reviews")}
READY_S, LAST_LINES = 300, 15


# ============= Steps =============


class StepError(RuntimeError):
    """A step did not do its part; the message says why."""


@dataclass
class Step:
    """What came of one step."""

    name: str
    o_ok: bool
    seconds: float
    note: str = ""


def run_logged(command: list[str], log: Path, o_show: bool = False) -> int:
    """Run a command with its output in a file, and on the terminal as well if `o_show`."""
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    with log.open("a") as out, subprocess.Popen(command, cwd=REPO_ROOT, **options) as process:
        for line in process.stdout:
            out.write(line)
            if o_show:
                print(line, end="", flush=True)
    return process.returncode


class DockerTest:
    """
    The steps of a run. The first one that fails ends it; the logs are kept in any case.

    Parameters
    ----------
    folder : Path
        Receives the output of every step, the logs of the services, and the report of the tests.
    run : callable
        See `run_logged`.
    get : callable
        `httpx.get`, or a stand-in for tests.
    sleep : callable
        Waits a number of seconds.
    """

    def __init__(
        self,
        folder: Path,
        run: Callable[..., int] = run_logged,
        get: Callable[..., httpx.Response] = httpx.get,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.folder, self.run, self.get, self.sleep = folder, run, get, sleep
        self.steps: list[Step] = []
        self.report = folder / "tests.xml"

    def play(self) -> bool:
        """Run every step; returns whether all of them and every test went well."""
        plan = {
            "clean": lambda: self._command("clean", CLEAN),
            "build": lambda: self._command("build", [*COMPOSE, "build"]),
            "start": lambda: self._command("start", START),
            "first model": lambda: self._command("first model", FIRST_MODEL),
            "ready": self._ready,
            "tests": self._tests,
        }
        try:
            for name, step in plan.items():
                print(f"{name} ...", flush=True)
                began, note, o_ok = time.monotonic(), "", False
                try:
                    note, o_ok = step() or "", True
                except StepError as exc:
                    note = str(exc)
                except KeyboardInterrupt:
                    note = "stopped from the keyboard"
                self.steps.append(Step(name, o_ok, time.monotonic() - began, note))
                if not o_ok:
                    break
        finally:
            for name, command in SERVICES.items():
                self.run(command, self.folder / name)
        return all(step.o_ok for step in self.steps)

    def _command(self, name: str, command: list[str]) -> None:
        log = self.folder / f"{name.replace(' ', '-')}.log"
        code = self.run(command, log)
        if code:
            last = log.read_text().splitlines()[-LAST_LINES:] if log.exists() else []
            raise StepError("\n".join([f"exit code {code} of `{' '.join(command)}`", *last]))

    def _ready(self) -> None:
        """Every health check again, as services may restart, and then the two that say more."""
        self._command("ready", START)
        deadline = time.monotonic() + READY_S
        while late := self._late():
            if time.monotonic() > deadline:
                raise StepError(f"not ready after {READY_S} s: {'; '.join(late)}")
            self.sleep(2)

    def _late(self) -> list[str]:
        """Services that are not ready, with the reason."""
        late = []
        for name, url in READY.items():
            try:
                response = self.get(f"{url}/readyz", timeout=5)
            except httpx.HTTPError as exc:
                late.append(f"{name} does not answer ({type(exc).__name__})")
                continue
            if not response.is_success:
                late.append(f"{name} answers {response.status_code}: {response.text[:200]}")
        return late

    def _tests(self) -> str:
        command = [*TESTS, f"--junitxml={self.report}"]
        code = self.run(command, self.folder / "tests.log", o_show=True)
        if not self.report.exists():
            raise StepError(f"exit code {code}, and no report of the tests")
        counts = Counter(outcome for _, outcome, _ in read_report(self.report))
        note = ", ".join(f"{number} {outcome}" for outcome, number in counts.most_common())
        if code or not counts["passed"]:
            raise StepError(note or "no test was found")
        return note


# ============= Summary =============


def read_report(path: Path) -> list[tuple[str, str, str]]:
    """Name, outcome, and the first line of the reason of every test in a JUnit report."""
    tests = []
    for case in ElementTree.parse(path).iter("testcase"):
        name = f"{case.get('classname', '').rsplit('.', 1)[-1]}::{case.get('name')}"
        outcome, reason = "passed", ""
        for kind, word in (("failure", "failed"), ("error", "failed"), ("skipped", "skipped")):
            found = case.find(kind)
            if found is not None:
                outcome, reason = word, (found.get("message") or "").strip().split("\n")[0]
                break
        tests.append((name, outcome, reason))
    return tests


def summary(test: DockerTest) -> str:
    """The run in a few lines: each step, the tests that failed or were skipped, and the logs."""
    o_ok = all(step.o_ok for step in test.steps)
    lines = ["", f"docker-test: {'everything passed' if o_ok else 'FAILED'}"]
    for step in test.steps:
        minutes, seconds = divmod(round(step.seconds), 60)
        first, *more = step.note.split("\n")
        word = "ok" if step.o_ok else "FAILED"
        lines.append(f"  {step.name:<12} {word:<7} {minutes:>3}:{seconds:02d}  {first}".rstrip())
        lines += [f"    {line}" for line in more]
    if test.report.exists():
        for name, outcome, reason in read_report(test.report):
            if outcome != "passed":
                lines += [f"  {outcome}: {name}", f"    {reason[:300]}"]
    folder = test.folder
    shown = folder.relative_to(REPO_ROOT) if folder.is_relative_to(REPO_ROOT) else folder
    lines += [f"  logs: {shown}", "The stack is left running; `make down` stops it."]
    return "\n".join(lines)


def main() -> int:
    """Run the steps in a new folder below `logs/docker-test`, which git ignores."""
    folder = REPO_ROOT / "logs" / "docker-test" / f"{datetime.now():%Y-%m-%d-%H%M%S}"
    folder.mkdir(parents=True)
    print("This deletes the data of the stack: models, events, decisions, answers, and accounts.")
    test = DockerTest(folder)
    o_ok = test.play()
    text = summary(test)
    (folder / "summary.txt").write_text(f"{text.strip()}\n")
    print(text)
    return 0 if o_ok else 1


if __name__ == "__main__":
    sys.exit(main())
