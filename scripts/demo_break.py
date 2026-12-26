"""Demo: a break is repaired day by day, and then a burst of similar attacks waits for a person."""

import argparse
import sys
from datetime import UTC, datetime

from driftguard.benchmark.live_break import LiveBreak
from driftguard.common.mlflow_client import CHAMPION, MlflowRegistry, model_name
from driftguard.common.settings import get_settings

DATASET = "cicids2017"


def say(line: str) -> None:
    """Print one timestamped line."""
    print(f"[{datetime.now(UTC):%H:%M:%S}] {line}", flush=True)


def main() -> int:
    """Play the scenario against a stack that `make bootstrap-synthetic` has prepared."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=12)
    parser.add_argument("--per-day", type=int, default=1500)
    args = parser.parse_args()
    champion = MlflowRegistry(get_settings().mlflow_tracking_uri).get_alias(
        model_name(DATASET), CHAMPION
    )
    if champion is None or champion.tags.get("source", "synthetic") != "synthetic":
        say(
            "the demo needs a first model that was trained on synthetic traffic; run "
            "docker compose run --rm bootstrap python scripts/bootstrap.py --source synthetic "
            "--o-force-champion"
        )
        return 1
    scenario = LiveBreak(DATASET, days=args.days, break_day=4, per_day=args.per_day, say=say)
    say(f"model version {champion.version} serves; new normal traffic over UDP appears on day 0")
    try:
        report = scenario.run()
        serving = report["status"]["model"]
        say(f"model version {serving['version']} serves now, threshold {serving['threshold']:.3f}")
        burst = scenario.burst()
    except (TimeoutError, RuntimeError) as exc:
        say(f"stopped, {exc}; look at its log")
        return 1
    say(
        f"next morning: a burst of {burst['events']:,} similar attacks that the model lets pass; "
        f"{burst['waiting']:,} of them wait for one answer"
    )
    say(f"open {get_settings().reviews_url} to give it")
    say("an account for that: make account NAME=<your name> ROLE=reviewer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
