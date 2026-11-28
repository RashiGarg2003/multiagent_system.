"""History persistence is isolated by authenticated user ID."""

from pathlib import Path

from api.history import (
    clear_history,
    get_history,
    list_history,
    save_history,
)


def test_users_cannot_list_or_reopen_another_users_history(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "auth.sqlite3"
    response = {
        "status": "completed",
        "question": "Show revenue by month.",
        "thread_id": "shared-thread-id",
        "business_summary": "Sanitized summary.",
        "generated_sql": "SELECT 1",
    }

    save_history(database_path, "user-a", response)

    assert len(list_history(database_path, "user-a")) == 1
    assert list_history(database_path, "user-b") == []
    assert get_history(
        database_path,
        "user-b",
        "shared-thread-id",
    ) is None


def test_clear_history_deletes_only_current_users_records(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "auth.sqlite3"
    save_history(
        database_path,
        "user-a",
        {"status": "failed", "question": "Question A"},
    )
    save_history(
        database_path,
        "user-b",
        {"status": "failed", "question": "Question B"},
    )

    assert clear_history(database_path, "user-a") == 1
    assert list_history(database_path, "user-a") == []
    assert len(list_history(database_path, "user-b")) == 1


def test_failed_history_does_not_store_raw_backend_errors(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "auth.sqlite3"
    save_history(
        database_path,
        "user-a",
        {
            "status": "failed",
            "question": "A safe question",
            "error": {"message": "C:\\private\\secret.db"},
        },
    )

    record = get_history(database_path, "user-a", "some-id")
    assert record is None
    history_id = list_history(database_path, "user-a")[0]["history_id"]
    record = get_history(database_path, "user-a", history_id)
    assert record is not None
    assert record["response"]["error"]["message"] == (
        "The analytics request could not be completed."
    )


def test_history_http_endpoints_scope_records_to_bearer_user(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    import api.auth as auth
    import api.main as api_main

    database_path = tmp_path / "auth.sqlite3"
    monkeypatch.setattr(
        auth,
        "get_settings",
        lambda: SimpleNamespace(auth_database_path=database_path),
    )
    monkeypatch.setattr(
        api_main,
        "get_settings",
        lambda: SimpleNamespace(auth_database_path=database_path),
    )
    monkeypatch.setenv(
        "JWT_SECRET_KEY",
        "test-only-signing-key-with-at-least-32-bytes",
    )
    first_user = auth.create_authorized_user(
        "first",
        "first@example.test",
        "correct horse battery staple",
    )
    second_user = auth.create_authorized_user(
        "second",
        "second@example.test",
        "correct horse battery staple",
    )
    history_id = save_history(
        database_path,
        second_user.user_id,
        {
            "status": "completed",
            "question": "Second user's private conversation",
        },
    )
    token, _ = auth.create_access_token(first_user)
    api_main.app.dependency_overrides.clear()
    client = TestClient(api_main.app)
    headers = {"Authorization": f"Bearer {token}"}

    listing = client.get("/api/v1/history", headers=headers)
    foreign_record = client.get(
        f"/api/v1/history/{history_id}",
        headers=headers,
    )
    client.close()
    api_main.app.dependency_overrides.clear()

    assert listing.status_code == 200
    assert listing.json()["items"] == []
    assert foreign_record.status_code == 404
