"""Interactively create an authorized analytics user."""

import getpass
import sqlite3

from api.auth import create_authorized_user


def main() -> None:
    username = input("Username: ").strip()
    email = input("Email: ").strip()
    password = getpass.getpass("Password (12+ characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")

    try:
        user = create_authorized_user(
            username=username,
            email=email,
            password=password,
        )
    except (ValueError, sqlite3.IntegrityError) as exc:
        raise SystemExit(
            "User could not be created. Check the username/email and retry."
        ) from exc
    print(f"Authorized user created: {user.username} ({user.email})")


if __name__ == "__main__":
    main()
