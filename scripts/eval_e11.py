"""E11 on edits of Greek Wikipedia: a rehearsal on 2019 and 2020, then one run on the test years."""

import argparse
import subprocess
import time
from typing import Any

from driftguard.benchmark.revert_risk import RevertRisk, Sample, compare_models, fetch
from driftguard.benchmark.wikipedia_eval import REHEARSAL, TEST, run_e11
from driftguard.common.config import LoadedConfig, load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, load_results, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIG = REPO_ROOT / "configs" / "eval" / "e11.yaml"
NAMES = {REHEARSAL: "e11_rehearsal", TEST: "e11_wikipedia"}
SCORES = {REHEARSAL: "e11_revert_risk_rehearsal", TEST: "e11_revert_risk"}
# what may not change between the rehearsal and the test
FROZEN = ("src/driftguard", "scripts/eval_e11.py", "configs")
NOTES = {
    REHEARSAL: (
        "Rehearsal on 2019 and 2020 to try the evaluation and to see whether there are enough bad "
        "edits. It is no result: the years after 2020 are the test."
    ),
    TEST: (
        "Test on years that nobody had looked at, run once. An edit is bad if somebody else had "
        "reverted it and the revert still stood after 48 hours. Main values count the edits that "
        "people reverted. Reviewers are assumed to be right and to answer by the next day unless "
        "a row says otherwise."
    ),
}
SCORE_NOTES = (
    "Both models on the same sample of edits. Wikimedia's model reads what an edit changed, and it "
    "looks up what the author has done until today, so on old edits it knows a part of the future."
)


# ============= Guards =============


def digests(config: LoadedConfig) -> dict[str, str]:
    """SHA-256 of every config that a run uses, by its path."""
    paths = [v for k, v in config.data.items() if k.endswith("_config")]
    paths += list(config["live_configs"].values())
    named = {path: load_config(REPO_ROOT / path).sha256 for path in sorted(paths)}
    return {"configs/eval/e11.yaml": config.sha256, **named}


def git(*args: str) -> subprocess.CompletedProcess:
    """Run a git command that only reads."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def check_test(rehearsal: dict[str, Any] | None, used: dict[str, str], o_open: bool) -> None:
    """
    Refuse to open the test years too early or twice.

    Raises
    ------
    ValueError
        If the years were opened before, if nobody asked to open them, or if the code or a config
        differs from what the committed rehearsal ran.
    """
    if load_results(NAMES[TEST]) is not None:
        raise ValueError("the test years have been opened; this test runs once")
    if not o_open:
        raise ValueError("the test years are closed; --o-open-the-test-years opens them once")
    path = f"results/{NAMES[REHEARSAL]}.json"
    if rehearsal is None or git("ls-files", "--error-unmatch", path).returncode:
        raise ValueError("commit the result of the rehearsal first")
    if rehearsal["metrics"]["configs"] != used:
        raise ValueError("a config has changed since the rehearsal; rehearse again")
    if git("diff", "--quiet", rehearsal["git_sha"], "HEAD", "--", *FROZEN).returncode:
        raise ValueError("the code has changed since the rehearsal; rehearse again")


# ============= CLI =============


def main() -> None:
    """Run one stage, or compare its sample with Wikimedia's model, and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(NAMES), required=True)
    parser.add_argument("--o-scores", action="store_true", help="ask Wikimedia's model instead")
    parser.add_argument("--o-open-the-test-years", action="store_true", dest="o_open")
    parser.add_argument("--workers", type=int, default=4, help="seeds that share the machine")
    parser.add_argument("--threads", type=int, default=2, help="LightGBM threads per seed")
    args = parser.parse_args()
    configure_logging("eval-e11", level="WARNING")
    config, started = load_config(CONFIG), time.monotonic()
    used, source = digests(config), load_config(REPO_ROOT / config["source_config"])
    if git_dirty():
        raise ValueError("commit every change first; the result names the commit that produced it")
    folder = REPO_ROOT / source["processed_dir"]
    sample_path = folder / f"sample_{args.stage}.npz"

    def say(text: str) -> None:
        """One line of progress with the time since the start."""
        print(f"{(time.monotonic() - started) / 60:5.1f} min  {text}", flush=True)

    if args.o_scores:
        plan, sample = config["revert_risk"], Sample.load(sample_path)
        risk = fetch(sample.revision, RevertRisk(plan), folder / "revert_risk.jsonl", say)
        least = int(plan["min_rows_per_class"][args.stage])
        budget = load_config(REPO_ROOT / config["policy_config"])["false_alarm_budget"]
        metrics = compare_models(
            sample,
            risk,
            float(budget),
            {**config["metrics"], "min_rows_per_class": least},
            int(plan["newest_months"]),
        )
        name, notes = SCORES[args.stage], SCORE_NOTES
    else:
        if args.stage == TEST:
            check_test(load_results(NAMES[REHEARSAL]), used, args.o_open)
        metrics, sample = run_e11(config.data, args.stage, args.workers, args.threads)
        sample.save(sample_path)
        name, notes = NAMES[args.stage], NOTES[args.stage]
    metrics["configs"] = used
    path = write_results(name, metrics, config.path, notes=notes)
    say(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
