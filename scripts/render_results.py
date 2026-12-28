"""Rewrite the result tables of the docs from results/*.json; `--check` fails if one is stale."""

import argparse
import sys
from pathlib import Path

from driftguard.common.render import render_readme
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

DOCUMENTS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "results.md",
    REPO_ROOT / "docs" / "wikipedia-edits.md",
)


# ============= CLI =============


def main() -> int:
    """Render or check the tables; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, nargs="*", default=DOCUMENTS)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--check", action="store_true", dest="o_check")
    args = parser.parse_args()

    stale = []
    for path in args.documents:
        current = path.read_text()
        rendered = render_readme(current, args.results_dir)
        if rendered != current:
            stale.append(path.name)
            if not args.o_check:
                path.write_text(rendered)
    if args.o_check and stale:
        print(f"Result tables are stale in {', '.join(stale)}; run `make results`.")
        return 1
    print(f"Updated {', '.join(stale)}" if stale else "Result tables are up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
