"""SQLite-backed user authentication and signed bearer tokens."""

import os
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.dependencies import get_settings


JWT_ISSUER = "multi-agent-analytics"
JWT_ALGORITHM = "HS256"
_DEVELOPMENT_JWT_SECRET = secrets.token_urlsafe(48)
_PASSWORD_HASHER = PasswordHasher()
_BEARER = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    username: str
    email: str


def _database_path() -> Path:
    path = get_settings().auth_database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(
        _database_path(),
        timeout=10,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_users (
            user_id TEXT PRIMARY KEY,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            email TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
                CHECK (is_active IN (0, 1)),
            created_at TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


@contextmanager
def _connection():
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_authorized_user(
    username: str,
    email: str,
    password: str,
) -> AuthenticatedUser:
    normalized_username = username.strip()
    normalized_email = email.strip().casefold()
    if not normalized_username or not normalized_email:
        raise ValueError("Username and email are required.")
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    user_id = secrets.token_urlsafe(24)
    password_hash = _PASSWORD_HASHER.hash(password)
    created_at = datetime.now(timezone.utc).isoformat()

    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO auth_users
                (user_id, username, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                normalized_username,
                normalized_email,
                password_hash,
                created_at,
            ),
        )

    return AuthenticatedUser(
        user_id=user_id,
        username=normalized_username,
        email=normalized_email,
    )


def _user_from_row(row: sqlite3.Row) -> AuthenticatedUser:
    return AuthenticatedUser(
        user_id=str(row["user_id"]),
        username=str(row["username"]),
        email=str(row["email"]),
    )


def authenticate_user(
    username_or_email: str,
    password: str,
) -> AuthenticatedUser | None:
    login = username_or_email.strip()
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT user_id, username, email, password_hash, is_active
            FROM auth_users
            WHERE username = ? COLLATE NOCASE
               OR email = ? COLLATE NOCASE
            LIMIT 1
            """,
            (login, login),
        ).fetchone()

    if row is None or not bool(row["is_active"]):
        return None

    try:
        _PASSWORD_HASHER.verify(
            str(row["password_hash"]),
            password,
        )
    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
    ):
        return None
    return _user_from_row(row)


def get_active_user(user_id: str) -> AuthenticatedUser | None:
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT user_id, username, email
            FROM auth_users
            WHERE user_id = ? AND is_active = 1
            """,
            (user_id,),
        ).fetchone()
    return _user_from_row(row) if row is not None else None


def _jwt_secret() -> str:
    configured_secret = os.getenv("JWT_SECRET_KEY")
    if configured_secret:
        if len(configured_secret.encode("utf-8")) < 32:
            raise RuntimeError(
                "JWT_SECRET_KEY must contain at least 32 bytes."
            )
        return configured_secret
    return _DEVELOPMENT_JWT_SECRET


def _token_lifetime_minutes() -> int:
    raw_minutes = os.getenv("JWT_ACCESS_TOKEN_MINUTES", "30")
    try:
        minutes = int(raw_minutes)
    except ValueError as exc:
        raise RuntimeError(
            "JWT_ACCESS_TOKEN_MINUTES must be an integer."
        ) from exc
    if not 1 <= minutes <= 1440:
        raise RuntimeError(
            "JWT_ACCESS_TOKEN_MINUTES must be between 1 and 1440."
        )
    return minutes


def create_access_token(
    user: AuthenticatedUser,
    lifetime: timedelta | None = None,
) -> tuple[str, int]:
    now = datetime.now(timezone.utc)
    token_lifetime = lifetime or timedelta(
        minutes=_token_lifetime_minutes()
    )
    expires_at = now + token_lifetime
    payload: dict[str, Any] = {
        "sub": user.user_id,
        "username": user.username,
        "email": user.email,
        "iss": JWT_ISSUER,
        "iat": now,
        "exp": expires_at,
    }
    token = jwt.encode(
        payload,
        _jwt_secret(),
        algorithm=JWT_ALGORITHM,
    )
    return token, max(1, int(token_lifetime.total_seconds()))


def decode_access_token(token: str) -> AuthenticatedUser:
    try:
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            options={
                "require": ["sub", "exp", "iat", "iss"],
            },
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_active_user(subject)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(_BEARER),
    ],
) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)
