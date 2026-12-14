"""Interactive owner authentication setup and test."""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airmouse.security import AuthenticationError, OwnerAuthenticator


def main():
    auth = OwnerAuthenticator()

    if not auth.is_configured:
        print("\n=== AIR MOUSE OWNER SETUP ===")
        pin = getpass.getpass("Create an 8-12 digit owner PIN: ")
        confirmation = getpass.getpass("Confirm owner PIN: ")
        try:
            auth.setup(pin, confirmation)
        except AuthenticationError as exc:
            print(f"Setup failed: {exc}")
            return 1
        print("Owner PIN configured successfully.")

    print("\n=== AIR MOUSE OWNER LOGIN ===")
    pin = getpass.getpass("Enter owner PIN: ")

    try:
        if auth.verify(pin):
            print("Authentication successful.")
            print("Authenticated session is active for 15 minutes.")
            return 0
        print("Authentication failed or account temporarily locked.")
        return 1
    except AuthenticationError as exc:
        print(f"Authentication error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
