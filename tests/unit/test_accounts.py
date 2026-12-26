"""Tests for the accounts of the review screen: passwords, sessions, the lock, and the command."""

import getpass
import io
import runpy
import sys

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import MINUTE_MS
from driftguard.common.settings import REPO_ROOT, Settings, get_settings
from driftguard.decisions import accounts as module
from driftguard.decisions.accounts import (
    LOCK_MS,
    MOST_ATTEMPTS,
    REVIEWER,
    SESSION_MS,
    VIEWER,
    Accounts,
    LockedError,
    RefusedError,
    hash_password,
    is_password,
)
from driftguard.decisions.tables import accounts, migrate, sessions, sign_in_attempts

pytestmark = pytest.mark.unit
PASSWORD, WRONG = "correct horse battery", "wrong horse battery"


@pytest.fixture(autouse=True)
def cheap(monkeypatch):
    """Passwords are hashed with little work here."""
    monkeypatch.setitem(module.COST, "n", 2**4)


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return engine


@pytest.fixture
def people(engine):
    people = Accounts(engine)
    people.put("ana", REVIEWER, PASSWORD, 0)
    return people


def wrong_attempts(people, name, times, now_ms=0):
    for _ in range(times):
        with pytest.raises(RefusedError):
            people.sign_in(name, WRONG, now_ms)


# ----- passwords -----


def test_a_hash_has_its_own_salt_and_keeps_its_cost(monkeypatch):
    monkeypatch.undo()
    first, second = hash_password(PASSWORD), hash_password(PASSWORD)
    assert first != second and first.startswith("scrypt$32768$8$3$") and len(first) < 255
    # a password from before the cost was raised can still be checked
    monkeypatch.setitem(module.COST, "n", 2**4)
    assert is_password(PASSWORD, first) and not is_password(WRONG, first)


def test_only_sound_accounts_are_stored(people):
    for name, role, password in (
        ("Ana", REVIEWER, PASSWORD),
        ("", REVIEWER, PASSWORD),
        ("a" * 65, REVIEWER, PASSWORD),
        ("a b", REVIEWER, PASSWORD),
        ("ben", "admin", PASSWORD),
        ("ben", VIEWER, "eleven char"),
    ):
        with pytest.raises(ValueError):
            people.put(name, role, password, 0)
    assert [(a.name, a.role) for a in people.all()] == [("ana", REVIEWER)]


# ----- sessions -----


def test_a_session_ends_after_its_time_or_when_somebody_signs_out(people):
    token, session = people.sign_in(" Ana ", PASSWORD, 5)
    assert (session.name, session.role, session.expires_at) == ("ana", REVIEWER, 5 + SESSION_MS)
    assert people.session(token, 5 + SESSION_MS - 1) == session
    assert people.session(token, 5 + SESSION_MS) is None
    assert people.session("another token", 6) is None and people.session("", 6) is None
    other, _ = people.sign_in("ana", PASSWORD, 7)
    people.sign_out(token)
    assert people.session(token, 8) is None and people.session(other, 8) is not None


def test_the_database_holds_neither_the_password_nor_the_token(engine, people):
    token, _ = people.sign_in("ana", PASSWORD, 5)
    with engine.connect() as connection:
        stored = [
            str(row)
            for table in (accounts, sessions, sign_in_attempts)
            for row in connection.execute(select(table))
        ]
    assert len(stored) == 2 and not any(PASSWORD in row or token in row for row in stored)


def test_a_changed_or_removed_account_is_signed_out(engine, people):
    token, _ = people.sign_in("ana", PASSWORD, 5)
    people.put("ana", VIEWER, WRONG, 6)
    assert people.session(token, 7) is None
    with pytest.raises(RefusedError):
        people.sign_in("ana", PASSWORD, 7)
    token, session = people.sign_in("ana", WRONG, 8)
    assert session.role == VIEWER
    people.remove("ana")
    assert people.session(token, 9) is None and people.all() == []
    with engine.connect() as connection:  # nothing is left for a later account of this name
        assert connection.execute(select(sessions)).all() == []
    with pytest.raises(KeyError):
        people.remove("ana")


def test_old_sessions_are_cleared_when_somebody_signs_in(engine, people):
    people.sign_in("ana", PASSWORD, 5)
    people.sign_in("ana", PASSWORD, 5 + SESSION_MS)
    with engine.connect() as connection:
        assert len(connection.execute(select(sessions)).all()) == 1


# ----- lock -----


@pytest.mark.parametrize("name", ["ana", "nobody"])
def test_five_wrong_passwords_lock_a_name_whether_it_exists_or_not(people, name):
    wrong_attempts(people, name, MOST_ATTEMPTS, now_ms=1000)
    for later in (0, 14 * MINUTE_MS):  # an attempt that is not checked does not extend the lock
        with pytest.raises(LockedError) as locked:
            people.sign_in(name, PASSWORD, 1000 + later)
        assert locked.value.wait_ms == LOCK_MS - later
    if name == "ana":
        assert people.sign_in(name, PASSWORD, 1000 + LOCK_MS)[1].name == name
    else:
        wrong_attempts(people, name, 1, now_ms=1000 + LOCK_MS)


def test_the_right_password_and_time_make_earlier_attempts_forgotten(people):
    wrong_attempts(people, "ana", MOST_ATTEMPTS - 1)
    people.sign_in("ana", PASSWORD, 0)
    wrong_attempts(people, "ana", MOST_ATTEMPTS - 1)
    wrong_attempts(people, "ana", MOST_ATTEMPTS, now_ms=LOCK_MS)
    with pytest.raises(LockedError):
        people.sign_in("ana", PASSWORD, LOCK_MS)


def test_every_process_counts_the_attempts_together(engine, people):
    for number in range(MOST_ATTEMPTS):
        wrong_attempts(people if number % 2 else Accounts(engine), "ana", 1)
    with pytest.raises(LockedError):
        Accounts(engine).sign_in("ana", PASSWORD, 0)
    people.put("ana", REVIEWER, PASSWORD, 0)  # a new password lifts the lock
    assert people.sign_in("ana", PASSWORD, 0)[1].name == "ana"


def test_a_name_that_no_account_can_have_is_never_stored(engine, people):
    for name in ("x" * 65, "a\x00b", "ana; --"):
        with pytest.raises(RefusedError):
            people.sign_in(name, PASSWORD, 0)
    with engine.connect() as connection:
        assert connection.execute(select(sign_in_attempts)).all() == []


# ----- command -----


class Terminal(io.StringIO):
    """An input at which a person sits."""

    def isatty(self):
        return True


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    """The command against a database that nobody has prepared; returns its code and its output."""
    url = f"sqlite:///{tmp_path / 'log.db'}"
    settings = Settings(_env_file=None, DECISION_LOG_URL=url)
    get_settings.cache_clear()
    monkeypatch.setattr("driftguard.common.settings.get_settings", lambda: settings)

    def run(*args, typed="", stdin=io.StringIO):
        monkeypatch.setattr(sys, "argv", ["account.py", *args])
        monkeypatch.setattr(sys, "stdin", stdin(typed))
        with pytest.raises(SystemExit) as end:
            runpy.run_path(str(REPO_ROOT / "scripts" / "account.py"), run_name="__main__")
        return end.value.code, capsys.readouterr().out.strip()

    run.engine = create_engine(url)
    return run


def test_the_command_adds_lists_and_removes_accounts(command):
    assert command("ana", "--role", REVIEWER, typed=f"{PASSWORD}\n")[0] == 0
    assert command("ben", "--role", VIEWER, typed=PASSWORD)[1] == "ben can sign in as a viewer"
    assert command() == (0, "ana  reviewer\nben  viewer")
    assert Accounts(command.engine).sign_in("ana", PASSWORD, 0)[1].role == REVIEWER
    assert command("ana", "--remove")[0] == 0 and command() == (0, "ben  viewer")
    code, text = command("ana", "--remove")
    assert code == 1 and "no account" in text
    code, text = command("ana", "--role", REVIEWER, typed="short\n")
    assert code == 1 and "at least 12" in text
    for wrong in (("ana",), ("ana", "--role", REVIEWER, "--remove")):
        assert command(*wrong)[0] == 2


def test_a_person_types_the_password_twice(command, monkeypatch):
    typed = [PASSWORD, WRONG, PASSWORD, PASSWORD]
    monkeypatch.setattr(getpass, "getpass", lambda prompt: typed.pop(0))
    code, text = command("ana", "--role", REVIEWER, stdin=Terminal)
    assert code == 1 and "differ" in text
    assert command("ana", "--role", REVIEWER, stdin=Terminal)[0] == 0 and typed == []
