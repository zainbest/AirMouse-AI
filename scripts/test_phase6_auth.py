import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pathlib import Path
from tempfile import TemporaryDirectory

from airmouse.security import AuthenticationError, OwnerAuthenticator

with TemporaryDirectory() as folder:
    auth = OwnerAuthenticator(Path(folder) / "owner_auth.json")

    # 1. Setup
    auth.setup("12345678", "12345678")
    assert auth.is_configured
    print("PASS: PIN setup")

    # 2. Correct PIN
    assert auth.verify("12345678")
    assert auth.is_authenticated
    print("PASS: Correct PIN login")

    # 3. Logout
    auth.logout()
    assert not auth.is_authenticated
    print("PASS: Logout")

    # 4. Incorrect PIN
    assert not auth.verify("87654321")
    print("PASS: Incorrect PIN rejected")

    # 5. Lockout after five failed attempts
    for _ in range(4):
        assert not auth.verify("00000000")
    assert not auth.verify("00000000")
    assert not auth.verify("12345678")
    print("PASS: Five failures trigger lockout")

    # 6. Invalid PIN setup
    other = OwnerAuthenticator(Path(folder) / "other.json")
    try:
        other.setup("1234", "1234")
        raise AssertionError("Short PIN was accepted")
    except AuthenticationError:
        print("PASS: Short PIN rejected")

print("\nAll Phase 6A security checks passed.")

