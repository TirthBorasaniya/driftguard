"""Integration: the image serves the review screen, and people sign in to it with an account."""

import re
import secrets
import subprocess
from collections.abc import Iterator

import httpx
import pytest

from driftguard.common.settings import get_settings
from driftguard.decisions.accounts import REVIEWER, VIEWER
from driftguard.decisions.api import COOKIE

pytestmark = pytest.mark.integration


def account(*args: str, password: str = "") -> None:
    """Run the account command where `make account` runs it."""
    command = ["docker", "compose", "exec", "-T", "reviews", "python", "scripts/account.py", *args]
    subprocess.run(command, input=f"{password}\n", capture_output=True, text=True, check=True)


@pytest.fixture
def people() -> Iterator[dict[str, tuple[str, str]]]:
    """Name and password of a reviewer and of a viewer that exist during the test."""
    tag = secrets.token_hex(4)
    people = {role: (f"it-{role}-{tag}", secrets.token_urlsafe(16)) for role in (REVIEWER, VIEWER)}
    for role, (name, password) in people.items():
        account(name, "--role", role, password=password)
    yield people
    for name, _ in people.values():
        account(name, "--remove")


@pytest.fixture
def browser() -> Iterator[httpx.Client]:
    with httpx.Client(base_url=get_settings().reviews_url, timeout=10) as client:
        yield client


def test_the_image_serves_the_screen_with_its_assets(browser):
    page = browser.get("/").raise_for_status()
    assert '<div id="root">' in page.text
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
    assert {path.rsplit(".", 1)[1] for path in assets} == {"js", "css"}
    for path in assets:
        assert "immutable" in browser.get(path).raise_for_status().headers["cache-control"]


def test_a_viewer_reads_and_only_a_reviewer_answers(browser, people):
    assert browser.get("/groups").status_code == 401
    body = {"verdict": "unsure", "question": 1}
    # a reviewer gets as far as the group, which does not exist
    for role, expected in ((VIEWER, 403), (REVIEWER, 404)):
        name, password = people[role]
        wrong = browser.post("/session", json={"name": name, "password": "not the password"})
        assert wrong.status_code == 401
        signed_in = browser.post("/session", json={"name": name, "password": password})
        assert signed_in.raise_for_status().json()["role"] == role
        assert browser.get("/groups").is_success and browser.get("/status").is_success
        assert browser.post("/groups/no-such-group/answer", json=body).status_code == expected
        browser.delete("/session").raise_for_status()
        assert COOKIE not in browser.cookies and browser.get("/groups").status_code == 401
