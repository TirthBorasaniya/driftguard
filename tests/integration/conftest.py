"""Integration fixtures: the Compose stack must already be running and bootstrapped."""

import pytest

from .helpers import StackNotReadyError, local_stack


@pytest.fixture(scope="session", autouse=True)
def stack_ready():
    """Run the tests against the local stack; stop with a clear message when it is not ready."""
    try:
        with local_stack():
            yield
    except StackNotReadyError as exc:
        pytest.exit(f"stack not ready ({exc}); run `make up && make bootstrap`")
