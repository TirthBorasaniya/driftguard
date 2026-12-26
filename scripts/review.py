"""List the events that wait for a review, or answer one: `review.py [<event id> normal|attack]`."""

import argparse
import getpass
import sys
from datetime import UTC, datetime

import httpx

from driftguard.common.settings import get_settings


def main() -> int:
    """Talk to the review API with the admin token of this environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_id", nargs="?")
    parser.add_argument("verdict", nargs="?", choices=("normal", "attack"))
    parser.add_argument("--reviewer", default=getpass.getuser())
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if (args.event_id is None) != (args.verdict is None):
        parser.error("give both an event id and a verdict, or neither")
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=10) as client:
        if args.event_id:
            body = {"verdict": args.verdict, "reviewer": args.reviewer}
            response = client.post(f"/reviews/{args.event_id}", json=body)
            answer = response.json()
            print(answer if response.is_success else f"not stored: {answer['detail']}")
            return 0 if response.is_success else 1
        response = client.get("/reviews", params={"limit": args.limit})
        response.raise_for_status()
        listed = response.json()
    print(f"{listed['open']} events of {listed['dataset']} wait for a review")
    for row in listed["reviews"]:
        at = datetime.fromtimestamp(row["event_time"] / 1000, tz=UTC)
        print(
            f"{row['event_id']}  {at:%Y-%m-%d %H:%M}  {row['segment']}  {row['reason']}  score "
            f"{row['score']:.3f} (threshold {row['threshold']:.3f}), the model says "
            f"{row['model_decision']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
