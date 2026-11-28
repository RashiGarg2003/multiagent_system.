"""Project-root-relative database path regressions."""

from pathlib import Path

from api.dependencies import (
    DEFAULT_AUTH_DATABASE_PATH,
    DEFAULT_DATABASE_PATH,
    PROJECT_ROOT,
    get_settings,
)
from database.db_manager import DatabaseManager
from mcp_layer.client import InternalMCPClient


def test_default_database_is_in_project_data_directory() -> None:
    expected = PROJECT_ROOT / "data" / "northwind.db"

    assert DEFAULT_DATABASE_PATH == expected
    assert DatabaseManager().database_path == expected
    assert expected.is_file()
    assert not (PROJECT_ROOT / "database" / "northwind.db").exists()


def test_mcp_client_defaults_to_relocated_database() -> None:
    client = InternalMCPClient()

    assert client.database_path == Path(__file__).resolve().parent.parent / "data" / "northwind.db"


def test_relative_database_environment_paths_resolve_from_project_root(
    monkeypatch,
) -> None:
    monkeypatch.setenv("DATABASE_PATH", "data/northwind.db")
    monkeypatch.setenv("AUTH_DATABASE_PATH", "data/test-auth.sqlite3")
    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.database_path == DEFAULT_DATABASE_PATH
    assert settings.auth_database_path == (
        PROJECT_ROOT / "data" / "test-auth.sqlite3"
    )
    assert DEFAULT_AUTH_DATABASE_PATH == (
        PROJECT_ROOT / "data" / "auth.sqlite3"
    )


def test_relative_database_manager_path_resolves_from_project_root() -> None:
    manager = DatabaseManager(database_path="data/northwind.db")

    assert manager.database_path == DEFAULT_DATABASE_PATH
