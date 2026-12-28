"""People who sign in to the review screen: their passwords, their sessions, and failed attempts."""

import hashlib
import hmac
import re
import secrets
import threading
from dataclasses import dataclass

from sqlalchemy import Connection, Engine, case, delete, select

from driftguard.common.clock import MINUTE_MS
from driftguard.decisions.tables import accounts, insert, sessions, sign_in_attempts

# ============= Constants =============

# a reviewer answers questions, a viewer only reads
ROLES = REVIEWER, VIEWER = "reviewer", "viewer"
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
MIN_PASSWORD = 12
SESSION_MS = 12 * 60 * MINUTE_MS
# after this many wrong passwords in a row nobody can sign in under the name for a while
MOST_ATTEMPTS, LOCK_MS = 5, 15 * MINUTE_MS
# one check of a password takes 32 MB of memory and about a tenth of a second
COST = {"n": 2**15, "r": 8, "p": 3}


# ============= Passwords =============


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    # OpenSSL needs a little more than the 128 * n * r bytes of the algorithm
    limit = 256 * n * r
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=limit, dklen=32)


def hash_password(password: str) -> str:
    """Salted hash of a password, as text that also holds its cost."""
    salt = secrets.token_bytes(16)
    cost = "$".join(str(value) for value in COST.values())
    return f"scrypt${cost}${salt.hex()}${_scrypt(password, salt, **COST).hex()}"


def is_password(password: str, stored: str) -> bool:
    """Whether `stored` is a hash of this password."""
    _, n, r, p, salt, digest = stored.split("$")
    given = _scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p))
    return hmac.compare_digest(given, bytes.fromhex(digest))


# ============= Records =============


@dataclass(frozen=True)
class Account:
    """Somebody who may sign in."""

    name: str
    role: str
    created_at: int


@dataclass(frozen=True)
class Session:
    """Somebody who is signed in until `expires_at` (wall clock in ms)."""

    name: str
    role: str
    expires_at: int


@dataclass(frozen=True)
class Caller:
    """Who sends a request: somebody who has signed in, or a script, which has no name."""

    name: str | None
    role: str

    def named(self, given: str | None) -> str:
        """
        The name under which a change is stored.

        Parameters
        ----------
        given : str or None
            The name in the request; a script has to say who decided.

        Raises
        ------
        ValueError
            If there is no name, or somebody who has signed in uses another one.
        """
        name = self.name or given
        if name is None:
            raise ValueError("`reviewer` has to say who decided")
        if given not in (None, name):
            raise ValueError("whoever has signed in answers under that name")
        return name


class RefusedError(RuntimeError):
    """The name is unknown or the password is wrong; which of the two stays open."""


class LockedError(RuntimeError):
    """
    Too many wrong passwords in a row for this name.

    Attributes
    ----------
    wait_ms : int
        Time until the next attempt is checked.
    """

    def __init__(self, wait_ms: int):
        super().__init__(f"locked for {wait_ms} ms")
        self.wait_ms = wait_ms


# ============= Accounts =============


class Accounts:
    """
    Accounts of the review screen and who is signed in.

    Names have no upper case. The database keeps hashes only, of the passwords and of the tokens
    that browsers send back.

    Parameters
    ----------
    engine : Engine
        Migrated decision log database.
    """

    def __init__(self, engine: Engine):
        self.engine = engine
        # attempts are checked one after the other, so that many of them cannot use up the memory
        self._turn = threading.Lock()
        # what an unknown name is checked against, so that it takes as long as a known one
        self._nobody = hash_password(secrets.token_urlsafe())

    # ----- management -----

    def put(self, name: str, role: str, password: str, now_ms: int) -> None:
        """
        Create an account, or give an existing one this role and password and sign it out.

        Raises
        ------
        ValueError
            If the name, the role, or the password is not allowed.
        """
        if not NAME.fullmatch(name):
            raise ValueError("a name has up to 64 characters of a-z, 0-9, dot, dash, underscore")
        if role not in ROLES:
            raise ValueError(f"a role is one of {', '.join(ROLES)}")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"a password has at least {MIN_PASSWORD} characters")
        row = {"name": name, "role": role, "password": hash_password(password)}
        with self.engine.begin() as connection:
            statement = insert(connection, accounts).values(**row, created_at=int(now_ms))
            changed = {column: statement.excluded[column] for column in ("role", "password")}
            connection.execute(
                statement.on_conflict_do_update(index_elements=["name"], set_=changed)
            )
            self._sign_out_everywhere(connection, name)

    def remove(self, name: str) -> None:
        """
        Delete an account and sign it out; its answers stay in the log.

        Raises
        ------
        KeyError
            If there is no such account.
        """
        with self.engine.begin() as connection:
            if not connection.execute(delete(accounts).where(accounts.c.name == name)).rowcount:
                raise KeyError(name)
            self._sign_out_everywhere(connection, name)

    @staticmethod
    def _sign_out_everywhere(connection: Connection, name: str) -> None:
        connection.execute(delete(sessions).where(sessions.c.account == name))
        connection.execute(delete(sign_in_attempts).where(sign_in_attempts.c.name == name))

    def all(self) -> list[Account]:
        """Every account by name."""
        query = select(accounts.c.name, accounts.c.role, accounts.c.created_at)
        with self.engine.connect() as connection:
            return [Account(*row) for row in connection.execute(query.order_by(accounts.c.name))]

    # ----- sessions -----

    def _count_attempt(self, name: str, now_ms: int) -> None:
        """Count an attempt before it is checked; raises `LockedError` if there were too many."""
        old, forgotten = sign_in_attempts.c, sign_in_attempts.c.last_at <= now_ms - LOCK_MS
        with self.engine.begin() as connection:
            connection.execute(delete(sign_in_attempts).where(forgotten))
            statement = insert(connection, sign_in_attempts)
            statement = statement.values(name=name, attempts=1, last_at=int(now_ms))
            # attempts that are not checked do not make the lock longer
            checked = case((old.attempts < MOST_ATTEMPTS, int(now_ms)), else_=old.last_at)
            statement = statement.on_conflict_do_update(
                index_elements=["name"], set_={"attempts": old.attempts + 1, "last_at": checked}
            )
            row = connection.execute(statement.returning(old.attempts, old.last_at)).one()
        if row.attempts > MOST_ATTEMPTS:
            raise LockedError(row.last_at + LOCK_MS - now_ms)

    def sign_in(self, name: str, password: str, now_ms: int) -> tuple[str, Session]:
        """
        Check a password and begin a session.

        Returns
        -------
        token, session : tuple
            The secret that the browser sends back, which is stored nowhere, and the session.

        Raises
        ------
        RefusedError
            If the name is unknown or the password wrong.
        LockedError
            If the name had too many wrong passwords in a row.
        """
        name = name.strip().lower()
        with self._turn:
            row = None
            if NAME.fullmatch(name):
                self._count_attempt(name, now_ms)
                with self.engine.connect() as connection:
                    query = select(accounts).where(accounts.c.name == name)
                    row = connection.execute(query).first()
            o_right = is_password(password, row.password if row else self._nobody)
        if row is None or not o_right:
            raise RefusedError(name)
        token, session = secrets.token_urlsafe(32), Session(name, row.role, now_ms + SESSION_MS)
        with self.engine.begin() as connection:
            connection.execute(delete(sign_in_attempts).where(sign_in_attempts.c.name == name))
            connection.execute(delete(sessions).where(sessions.c.expires_at <= now_ms))
            row = {"digest": _digest(token), "account": name, "expires_at": session.expires_at}
            connection.execute(sessions.insert(), [row])
        return token, session

    def session(self, token: str, now_ms: int) -> Session | None:
        """The session that a token belongs to, None if it has ended or never was."""
        query = (
            select(accounts.c.name, accounts.c.role, sessions.c.expires_at)
            .join(accounts, accounts.c.name == sessions.c.account)
            .where(sessions.c.digest == _digest(token), sessions.c.expires_at > now_ms)
        )
        with self.engine.connect() as connection:
            row = connection.execute(query).first()
        return Session(*row) if row else None

    def sign_out(self, token: str) -> None:
        """End a session."""
        with self.engine.begin() as connection:
            connection.execute(delete(sessions).where(sessions.c.digest == _digest(token)))


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
