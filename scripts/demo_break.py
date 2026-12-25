"""Demo: a break is suspected, reviewed, and repaired by the default strategy, day by day."""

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
    except TimeoutError as exc:
        say(f"stopped, {exc}; look at its log")
        return 1
    serving = report["strategy"]["serving"]
    say(f"model version {serving['version']} serves now, threshold {serving['threshold']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
