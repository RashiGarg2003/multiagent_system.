"""Authentication, JWT expiry, and protected-route regressions."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.auth as auth
from api.main import app, get_application_services


@pytest.fixture
def auth_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database_path = tmp_path / "auth.sqlite3"
    monkeypatch.setattr(
        auth,
        "get_settings",
        lambda: SimpleNamespace(auth_database_path=database_path),
    )
    monkeypatch.setenv(
        "JWT_SECRET_KEY",
        "test-only-signing-key-with-at-least-32-bytes",
    )
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "30")
    return database_path


def test_passwords_are_argon2_hashed_and_credentials_are_verified(
    auth_database: Path,
) -> None:
    user = auth.create_authorized_user(
        "analyst",
        "analyst@example.test",
        "correct horse battery staple",
    )

    assert auth.authenticate_user(
        "analyst@example.test",
        "correct horse battery staple",
    ) == user
    assert auth.authenticate_user("analyst", "incorrect password") is None

    import sqlite3

    with sqlite3.connect(auth_database) as connection:
        password_hash = connection.execute(
            "SELECT password_hash FROM auth_users WHERE user_id = ?",
            (user.user_id,),
        ).fetchone()[0]
    assert password_hash.startswith("$argon2id$")
    assert password_hash != "correct horse battery staple"


def test_expired_jwt_is_rejected(auth_database: Path) -> None:
    user = auth.create_authorized_user(
        "expired",
        "expired@example.test",
        "correct horse battery staple",
    )
    token, _ = auth.create_access_token(
        user,
        lifetime=timedelta(seconds=-1),
    )

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as error:
        auth.decode_access_token(token)
    assert error.value.status_code == 401


def test_auth_me_requires_valid_bearer_token(auth_database: Path) -> None:
    user = auth.create_authorized_user(
        "protected",
        "protected@example.test",
        "correct horse battery staple",
    )
    token, _ = auth.create_access_token(user)
    app.dependency_overrides.clear()
    app.dependency_overrides[get_application_services] = lambda: object()

    client = TestClient(app)
    anonymous = client.get("/api/v1/auth/me")
    authenticated = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    client.close()

    app.dependency_overrides.clear()
    assert anonymous.status_code == 401
    assert authenticated.status_code == 200
    assert authenticated.json()["user_id"] == user.user_id


def test_login_endpoint_issues_a_token_for_valid_credentials(
    auth_database: Path,
) -> None:
    user = auth.create_authorized_user(
        "login-user",
        "login@example.test",
        "correct horse battery staple",
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/auth/login",
        json={
            "username_or_email": user.email,
            "password": "correct horse battery staple",
        },
    )
    client.close()

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["user"]["user_id"] == user.user_id


def test_analytics_endpoint_requires_bearer_token(
    auth_database: Path,
) -> None:
    app.dependency_overrides.clear()
    app.dependency_overrides[get_application_services] = lambda: object()
    client = TestClient(app)
    response = client.post(
        "/api/v1/analytics/query",
        json={"question": "Show monthly revenue trend."},
    )
    client.close()
    app.dependency_overrides.clear()

    assert response.status_code == 401
