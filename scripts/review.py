"""List the questions that wait for a review, or answer one: `review.py [<group> <verdict>]`."""

import argparse
import getpass
import sys
from datetime import UTC, datetime

import httpx

from driftguard.common.settings import get_settings


def main() -> int:
    """Talk to the review API with the admin token of this environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?")
    parser.add_argument("verdict", nargs="?", choices=("normal", "attack", "unsure"))
    parser.add_argument("--question", type=int, default=1, help="newest question that you saw")
    parser.add_argument("--reviewer", default=getpass.getuser())
    parser.add_argument("--change", action="store_true", help="replace the last answer")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if (args.group is None) != (args.verdict is None):
        parser.error("give both a group and a verdict, or neither")
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=10) as client:
        if args.group:
            body = {"verdict": args.verdict, "question": args.question}
            body |= {"reviewer": args.reviewer, "change": args.change}
            response = client.post(f"/groups/{args.group}/answer", json=body)
            answer = response.json()
            if not response.is_success:
                print(f"not stored: {answer['detail']}")
                return 1
            print(f"{answer['decided']} events are decided: {args.verdict}")
            return 0
        response = client.get("/groups", params={"limit": args.limit})
        response.raise_for_status()
        listed = response.json()
    print(f"{listed['waiting']} questions of {listed['dataset']} wait for a review")
    for group in listed["groups"]:
        first, last = (
            datetime.fromtimestamp(group[name] / 1000, tz=UTC) for name in ("first_ms", "last_ms")
        )
        print(
            f"{group['id']}  question {group['question']}  {first:%Y-%m-%d %H:%M} to "
            f"{last:%H:%M}  {group['segment']}  {group['reason']}  "
            f"{group['waiting']} of {group['events']} events wait, score "
            f"{group['low_score']:.3f} to {group['high_score']:.3f} (alarm from "
            f"{group['threshold']:.3f}), the model says {group['model_decision']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
