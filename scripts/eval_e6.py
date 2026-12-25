"""E6 recovery policy on Kyoto: writes results/e6_tuning.json, then results/e6_recovery.json."""

import argparse
import subprocess

from driftguard.benchmark.recovery_eval import check_tuned, final
from driftguard.benchmark.tuning import tune
from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging
from driftguard.common.results import git_dirty, load_results, write_results
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIGS = REPO_ROOT / "configs" / "eval"
TUNING, BREAKS = "e6_tuning", "e7_injected_breaks"
NOTES = {
    "tune": (
        "Settings are chosen on 2008 to 2010 and on injected breaks in these years; later events "
        "are not loaded. The training recipe is chosen for monthly retraining, the baseline."
    ),
    "final": (
        "Settings frozen on 2008 to 2010 and on injected breaks. The years 2011 to 2015 had been "
        "looked at during the design, so they are not an untouched test. The live policy runs "
        "without its canary stage. Reviewers are assumed to be right and to answer by the next day "
        "unless a row says otherwise."
    ),
}


# ============= CLI =============


def is_tracked(name: str) -> bool:
    """True when git tracks this results file."""
    path = REPO_ROOT / "results" / f"{name}.json"
    out = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(path)], cwd=REPO_ROOT, capture_output=True
    )
    return out.returncode == 0


def main() -> None:
    """Run one stage and write its results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "final"), required=True)
    parser.add_argument("--workers", type=int, default=4, help="runs that share the machine")
    parser.add_argument("--threads", type=int, default=2, help="LightGBM threads per run")
    args = parser.parse_args()
    configure_logging("eval-e6", level="WARNING")
    config, breaks = load_config(CONFIGS / "e6.yaml"), load_config(CONFIGS / "e7.yaml")
    digests = {"e6": config.sha256, "e7": breaks.sha256}
    if args.stage == "tune":
        name = TUNING
        metrics = tune(config.data, breaks.data, args.workers, threads=args.threads)
    else:
        tuned = {
            name: load_config(REPO_ROOT / config[name]).data
            for name in ("policy_config", "hold_config")
        }
        for result in (TUNING, BREAKS):
            check_tuned(load_results(result), is_tracked(result), digests, tuned)
        if git_dirty():
            raise ValueError("commit every change before the final stage")
        tuning = load_results(TUNING)["metrics"]
        name = "e6_recovery"
        metrics = final(config.data, breaks.data, tuning, args.workers, threads=args.threads)
    metrics["configs"] = digests
    print(f"Wrote {write_results(name, metrics, config.path, notes=NOTES[args.stage])}")


if __name__ == "__main__":
    main()
