"""E7 injected breaks and segment hold: writes results/e7_injected_breaks.json."""

import argparse

from driftguard.benchmark.break_eval import run_e7
from driftguard.benchmark.recovery_eval import check_tuned
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import load_results, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIGS = REPO_ROOT / "configs" / "eval"
NOTES = (
    "Scenarios are real days from 2008 to 2010 in random order with one injected break. The policy "
    "and the hold were tuned on other scenarios and on the real years, so the numbers for the real "
    "years are not a test. Reviewers are assumed to be right and to answer by the next day unless "
    "a row says otherwise."
)


def main() -> None:
    """Run E7 with the settings of the tuning result and write its results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="runs that share the machine")
    parser.add_argument("--threads", type=int, default=2, help="LightGBM threads per run")
    args = parser.parse_args()
    configure_logging("eval-e7", level="WARNING")
    config, breaks = load_config(CONFIGS / "e6.yaml"), load_config(CONFIGS / "e7.yaml")
    digests, tuning = {"e6": config.sha256, "e7": breaks.sha256}, load_results("e6_tuning")
    # the recipe and the trial changed after this run (DECISIONS D-036 and D-037)
    policy = load_config(REPO_ROOT / config["policy_config"]).data
    check_tuned(tuning, True, digests, {"policy_config": policy})
    metrics = run_e7(
        config.data, breaks.data, tuning["metrics"], args.workers, threads=args.threads
    )
    metrics |= {"configs": digests, "tuning_run_id": tuning["run_id"]}
    print(f"Wrote {write_results('e7_injected_breaks', metrics, breaks.path, notes=NOTES)}")


if __name__ == "__main__":
    main()
