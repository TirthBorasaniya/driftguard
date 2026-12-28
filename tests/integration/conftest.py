"""Integration fixtures: the Compose stack must already be running and bootstrapped."""

from collections.abc import Iterator

import httpx
import pytest

from driftguard.common.settings import get_settings

from .helpers import StackNotReadyError, local_stack


@pytest.fixture(scope="session", autouse=True)
def stack_ready():
    """Run the tests against the local stack; stop with a clear message when it is not ready."""
    try:
        with local_stack():
            yield
    except StackNotReadyError as exc:
        pytest.exit(f"stack not ready ({exc}); run `make up && make bootstrap`")


@pytest.fixture(scope="module")
def api() -> Iterator[httpx.Client]:
    """The review API for a script, which has no account."""
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=30) as client:
        yield client
