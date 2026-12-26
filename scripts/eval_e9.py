"""E9 unknown attacks: writes results/e9_unknown_attacks.json."""

import argparse
import time

from driftguard.benchmark.unknown_attacks import Settings, run_e9
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIG = REPO_ROOT / "configs" / "eval" / "e9.yaml"
NOTES = (
    "Thursday and Friday had been seen before the detector existed: the first classifier was "
    "judged on them. The detector was developed and chosen on Monday to Wednesday. Reviewers are "
    "assumed to be right. Attacks without an effect on their target count as normal events."
)


def main() -> None:
    """Run both stages from a clean checkout and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, help="seeds that share the machine")
    parser.add_argument("--threads", type=int, default=1, help="math threads per seed")
    args = parser.parse_args()
    configure_logging("eval-e9", level="WARNING")
    if git_dirty():
        raise ValueError("commit every change first; the result names the commit that produced it")
    e9, started = load_config(CONFIG), time.monotonic()

    def say(text: str) -> None:
        """One line of progress with the time since the start."""
        print(f"{(time.monotonic() - started) / 60:5.1f} min  {text}", flush=True)

    metrics = run_e9(Settings.load(e9.data, args.threads), workers=args.workers, say=say)
    metrics["configs"] = {
        name: load_config(REPO_ROOT / e9[f"{name}_config"]).sha256
        for name in ("model", "detector", "hold")
    }
    path = write_results("e9_unknown_attacks", metrics, e9.path, notes=NOTES)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
