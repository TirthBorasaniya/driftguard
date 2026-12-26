"""E10 questions about groups of events: writes results/e10_review_groups.json."""

import argparse
import time

from driftguard.benchmark.review_groups import Settings, run_e10
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIG = REPO_ROOT / "configs" / "eval" / "e10.yaml"
NOTES = (
    "Monday to Wednesday are tuning days: the grouping rule and its values were found on them, so "
    "this is not a test. Reviewers answer at once and are right about the event that asks, unless "
    "stated otherwise. Attacks without an effect on their target count as normal events."
)


def main() -> None:
    """Run the comparison from a clean checkout and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, help="seeds that share the machine")
    parser.add_argument("--threads", type=int, default=1, help="math threads per seed")
    args = parser.parse_args()
    configure_logging("eval-e10", level="WARNING")
    if git_dirty():
        raise ValueError("commit every change first; the result names the commit that produced it")
    e10, started = load_config(CONFIG), time.monotonic()

    def say(text: str) -> None:
        """One line of progress with the time since the start."""
        print(f"{(time.monotonic() - started) / 60:5.1f} min  {text}", flush=True)

    metrics = run_e10(Settings.load(e10.data, args.threads), workers=args.workers, say=say)
    metrics["configs"] = {
        "source": load_config(REPO_ROOT / "configs" / "data" / "cicids2017.yaml").sha256,
        **{n: load_config(REPO_ROOT / e10[f"{n}_config"]).sha256 for n in ("model", "hold")},
    }
    path = write_results("e10_review_groups", metrics, e10.path, notes=NOTES)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
