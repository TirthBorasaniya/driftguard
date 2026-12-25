"""Bearer-token check shared by every HTTP endpoint that needs one."""

import hmac
from collections.abc import Callable
from typing import Annotated

from fastapi import Header, HTTPException

from driftguard.common.secrets import secret_problem


def token_check(expected: str) -> Callable[[str | None], None]:
    """
    FastAPI dependency that lets only requests with this token through.

    An empty, placeholder, or short token disables the endpoints (503) instead of protecting them
    with a value that anyone can guess.
    """

    def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
        """Reject requests without a valid admin bearer token."""
        problem = secret_problem(expected)
        if problem:
            raise HTTPException(503, f"admin API disabled: ADMIN_TOKEN is {problem}")
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            raise HTTPException(401, "invalid admin token")

    return require_token
