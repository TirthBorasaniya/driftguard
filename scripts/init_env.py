"""Create .env with generated secrets, or add the ones that an existing file lacks."""

import re
import secrets
import sys
from pathlib import Path

from driftguard.common.secrets import secret_problem
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

SECRET_KEYS = ("ADMIN_TOKEN", "IP_HASH_SALT", "GF_ADMIN_PASSWORD", "POSTGRES_PASSWORD")


# ============= Generation =============


def render_env(example: str) -> str:
    """Return the example text with every empty or placeholder secret replaced by a random one."""
    out = []
    for line in example.splitlines():
        match = re.fullmatch(rf"({'|'.join(SECRET_KEYS)})=(.*)", line)
        if match and secret_problem(match.group(2)):
            line = f"{match.group(1)}={secrets.token_urlsafe(32)}"
        out.append(line)
    return "\n".join(out) + "\n"


def missing_secrets(existing: str) -> dict[str, str]:
    """A new secret for every key that an existing file does not mention at all."""
    present = set(re.findall(r"^\s*(?:export\s+)?(\w+)\s*=", existing, re.M))
    return {key: secrets.token_urlsafe(32) for key in SECRET_KEYS if key not in present}


def other_addresses(existing: str, example: str) -> dict[str, str]:
    """
    The local stack's address for every one that an existing file sets to something else.

    An older version may have left it there. An address that is missing has a default that works.
    """
    line = r"^\s*(?:export\s+)?(\w+)\s*=[ \t]*[\"']?([^\s\"']*)"
    present = dict(re.findall(line, existing, re.M))
    local = {key: value for key, value in re.findall(line, example, re.M) if "localhost" in value}
    return {key: value for key, value in local.items() if present.get(key, value) != value}


def complete(target: Path, example: Path) -> str:
    """Write the file, or append the secrets that a newer version needs; returns what happened."""
    if not target.exists():
        target.write_text(render_env(example.read_text()))
        target.chmod(0o600)
        return f"Wrote {target} with generated secrets"
    existing = target.read_text()
    added = missing_secrets(existing)
    if added:
        with target.open("a", encoding="utf-8") as handle:
            handle.write("" if existing.endswith("\n") or not existing else "\n")
            handle.writelines(f"{key}={value}\n" for key, value in added.items())
        said = [f"Added {', '.join(added)} to {target.name}; the other lines are unchanged"]
    else:
        said = [f"{target.name} exists; leaving it unchanged"]
    # the value itself is not repeated, because an address can hold a password
    said += [
        f"Check {key} in {target.name}: it is not the address of the local stack, {address}"
        for key, address in other_addresses(existing, example.read_text()).items()
    ]
    return "\n".join(said)


def main() -> int:
    """Create or complete the .env of this checkout."""
    print(complete(REPO_ROOT / ".env", REPO_ROOT / ".env.example"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
