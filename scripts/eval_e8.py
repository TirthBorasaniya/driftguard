"""E8 default strategy: writes results/e8_default_strategy.json or results/e8_diagnostic.json."""

import argparse

from driftguard.benchmark.strategy_eval import run_diagnostic, run_test
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, load_results, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIGS = REPO_ROOT / "configs" / "eval"
NAMES = {"test": "e8_default_strategy", "diagnostic": "e8_diagnostic"}
NOTES = {
    "test": (
        "Scenarios are real days from 2008 to 2010 in random order with one injected break, drawn "
        "with seeds that neither tuning nor E7 used. Reviewers are assumed to be right and to "
        "answer by the next day unless a row says otherwise."
    ),
    "diagnostic": (
        "Diagnostic only. The years 2011 to 2015 had been seen, and the break of August 2014 "
        "suggested the changes that are replayed here."
    ),
}


def main() -> None:
    """Run one stage from a clean checkout and write its results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(NAMES), default="test")
    parser.add_argument("--workers", type=int, default=4, help="runs that share the machine")
    parser.add_argument("--threads", type=int, default=2, help="LightGBM threads per run")
    args = parser.parse_args()
    configure_logging("eval-e8", level="WARNING")
    if git_dirty():
        raise ValueError("commit every change first; the result names the commit that produced it")
    e8 = load_config(CONFIGS / "e8.yaml")
    config, breaks = load_config(CONFIGS / "e6.yaml"), load_config(REPO_ROOT / e8["scenarios"])
    common = {"workers": args.workers, "threads": args.threads}
    if args.stage == "test":
        metrics = run_test(config.data, breaks.data, e8.data, **common)
    else:
        targets = load_results("e6_tuning")["metrics"]["targets"]
        metrics = run_diagnostic(config.data, breaks.data, e8.data, targets, **common)
    metrics["configs"] = {"e6": config.sha256, "e7": breaks.sha256, "e8": e8.sha256}
    path = write_results(NAMES[args.stage], metrics, e8.path, notes=NOTES[args.stage])
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
