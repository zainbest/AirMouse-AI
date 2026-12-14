"""Local owner authentication for AirMouse AI."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

from airmouse.core.paths import user_data_dir


class AuthenticationError(Exception):
    """Raised when authentication setup or stored credentials are invalid."""


class OwnerAuthenticator:
    MAX_ATTEMPTS = 5
    LOCKOUT_SECONDS = 60
    SESSION_SECONDS = 15 * 60
    SCRYPT_N = 2**14
    SCRYPT_R = 8
    SCRYPT_P = 1

    def __init__(self, storage_path: Path | None = None):
        self.path = storage_path or user_data_dir() / "owner_auth.json"
        self._session_expires = 0.0

    @property
    def is_configured(self) -> bool:
        return self.path.is_file()

    def _read(self) -> dict:
        if not self.path.is_file():
            raise AuthenticationError("Owner PIN has not been configured.")
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not all(k in data for k in ("salt", "pin_hash", "failures", "locked_until")):
                raise ValueError("Missing authentication fields")
            return data
        except (OSError, ValueError, TypeError) as exc:
            raise AuthenticationError("Authentication data is invalid. Access denied.") from exc

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.path)

    @classmethod
    def _derive(cls, pin: str, salt: bytes) -> bytes:
        return hashlib.scrypt(
            pin.encode("utf-8"),
            salt=salt,
            n=cls.SCRYPT_N,
            r=cls.SCRYPT_R,
            p=cls.SCRYPT_P,
            dklen=32,
        )

    @staticmethod
    def _valid_pin(pin: str) -> bool:
        return isinstance(pin, str) and pin.isdigit() and 8 <= len(pin) <= 12

    def setup(self, pin: str, confirmation: str) -> None:
        if self.is_configured:
            raise AuthenticationError("Owner authentication is already configured.")
        if not self._valid_pin(pin):
            raise AuthenticationError("PIN must contain 8 to 12 digits.")
        if not hmac.compare_digest(pin, confirmation):
            raise AuthenticationError("PIN confirmation does not match.")

        salt = secrets.token_bytes(16)
        data = {
            "salt": salt.hex(),
            "pin_hash": self._derive(pin, salt).hex(),
            "failures": 0,
            "locked_until": 0.0,
        }
        self._save(data)

    def verify(self, pin: str) -> bool:
        data = self._read()
        now = time.time()

        if now < float(data["locked_until"]):
            return False

        try:
            salt = bytes.fromhex(data["salt"])
            expected = bytes.fromhex(data["pin_hash"])
            if len(salt) != 16 or len(expected) != 32:
                raise ValueError("Invalid credential length")
        except (ValueError, TypeError) as exc:
            raise AuthenticationError("Authentication data is invalid. Access denied.") from exc

        supplied = self._derive(pin if isinstance(pin, str) else "", salt)
        if hmac.compare_digest(supplied, expected):
            data["failures"] = 0
            data["locked_until"] = 0.0
            self._save(data)
            self._session_expires = time.monotonic() + self.SESSION_SECONDS
            return True

        data["failures"] = int(data["failures"]) + 1
        if data["failures"] >= self.MAX_ATTEMPTS:
            data["failures"] = 0
            data["locked_until"] = now + self.LOCKOUT_SECONDS
        self._save(data)
        return False

    @property
    def is_authenticated(self) -> bool:
        if time.monotonic() >= self._session_expires:
            self.logout()
            return False
        return True

    def logout(self) -> None:
        self._session_expires = 0.0
