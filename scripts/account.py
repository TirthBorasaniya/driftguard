"""List who may sign in to the review screen, or add, change, or remove an account."""

import argparse
import getpass
import sys
import time

from driftguard.common.settings import get_settings
from driftguard.decisions.accounts import ROLES, Accounts
from driftguard.decisions.tables import connect, migrate


def read_password(name: str) -> str:
    """Ask twice at a terminal; otherwise the password is the first line of the input."""
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\r\n")
    password = getpass.getpass(f"Password of {name}: ")
    if getpass.getpass("Once more: ") != password:
        raise ValueError("the two passwords differ")
    return password


def main() -> int:
    """Change the accounts in the decision log database, which only the containers can reach."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="without a name the accounts are listed")
    parser.add_argument("--role", choices=ROLES, help="a reviewer answers, a viewer only reads")
    parser.add_argument("--remove", action="store_true", help="delete the account")
    args = parser.parse_args()
    if args.name and args.remove == bool(args.role):
        parser.error("give either --role or --remove")
    url = get_settings().decision_log_url.get_secret_value()
    if not url:
        parser.error("DECISION_LOG_URL is not set; use `make account`, which runs in the stack")
    engine = connect(url)
    migrate(engine)
    people = Accounts(engine)
    try:
        if args.remove:
            people.remove(args.name)
            print(f"{args.name} has no account any more")
        elif args.name:
            people.put(args.name, args.role, read_password(args.name), int(time.time() * 1000))
            print(f"{args.name} can sign in as a {args.role}")
        else:
            for account in people.all():
                print(f"{account.name}  {account.role}")
    except ValueError as exc:
        print(f"not stored: {exc}")
        return 1
    except KeyError:
        print(f"{args.name} has no account")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
