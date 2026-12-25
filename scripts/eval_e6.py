"""E6 recovery policy on Kyoto: writes results/e6_tuning.json, then results/e6_recovery.json."""

import argparse
import subprocess
from pathlib import Path

from driftguard.benchmark.recovery_eval import check_frozen, final, tune
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, load_results, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

DEFAULT_CONFIG = REPO_ROOT / "configs" / "eval" / "e6.yaml"
TUNING = "e6_tuning"
NOTES = {
    "tune": (
        "Settings are chosen on 2008 to 2010 only; later events are not loaded. The training "
        "recipe is chosen for monthly retraining, the baseline."
    ),
    "final": (
        "Settings frozen on 2008 to 2010. The years 2011 to 2015 had been looked at during the "
        "design, so they are not an untouched test. The live policy runs without its canary stage."
    ),
}


# ============= CLI =============


def is_tracked(path: Path) -> bool:
    """True when git tracks the file."""
    out = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(path)], cwd=REPO_ROOT, capture_output=True
    )
    return out.returncode == 0


def main() -> None:
    """Run one stage and write its results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "final"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int, default=2, help="runs that share the machine")
    args = parser.parse_args()
    configure_logging("eval-e6", level="WARNING")
    config = load_config(args.config)
    if args.stage == "tune":
        name, metrics = TUNING, tune(config.data, args.workers)
    else:
        tuning = load_results(TUNING)
        policy = load_config(REPO_ROOT / config["policy_config"]).data
        tracked = is_tracked(REPO_ROOT / "results" / f"{TUNING}.json")
        check_frozen(config.sha256, policy, tuning, git_dirty(), tracked)
        name, metrics = "e6_recovery", final(config.data, tuning["metrics"], args.workers)
    print(f"Wrote {write_results(name, metrics, args.config, notes=NOTES[args.stage])}")


if __name__ == "__main__":
    main()
