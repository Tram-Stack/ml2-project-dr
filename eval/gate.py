"""Test-set seal (T-16).

Before the gate only the val split may be scored. Every evaluation entry point calls
``assert_can_score(splits)``; it raises ``SealedTestError`` for 'test' unless the receipt
``gate/OPENED.json`` (written once by ``python -m gate.open_gate``) exists and is valid.
After the gate, preds files must be byte-identical to the hashes locked in the receipt.
``ML2G_GATE_DIR`` overrides the gate directory (used by the unit tests only).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from common.io import REPO

RECEIPT_KEYS = {"opened_at_vn", "protocol_sha256", "preds_sha256"}


class SealedTestError(PermissionError):
    pass


def gate_dir() -> Path:
    return Path(os.environ.get("ML2G_GATE_DIR", REPO / "gate"))


def receipt_path() -> Path:
    return gate_dir() / "OPENED.json"


def read_receipt() -> dict | None:
    p = receipt_path()
    if not p.is_file():
        return None
    try:
        r = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise SealedTestError(f"gate receipt is not valid JSON: {e}") from e
    if not RECEIPT_KEYS.issubset(r):
        raise SealedTestError(f"gate receipt lacks keys {sorted(RECEIPT_KEYS - set(r))}")
    return r


def gate_opened() -> bool:
    return read_receipt() is not None


def assert_can_score(splits) -> None:
    if isinstance(splits, str):
        splits = [splits]
    splits = set(splits)
    unknown = splits - {"val", "test"}
    if unknown:
        raise ValueError(f"only val/test can be scored, got {sorted(unknown)}")
    if "test" in splits and not gate_opened():
        raise SealedTestError(
            "test split is sealed: gate/OPENED.json does not exist (T-16). Only val may be scored."
        )


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name


def assert_preds_locked(path) -> None:
    """After the gate: a preds file scored on test must match its hash in the receipt."""
    r = read_receipt()
    if r is None:
        raise SealedTestError("gate not opened")
    key = rel(path)
    want = r["preds_sha256"].get(key)
    if want is None:
        raise SealedTestError(f"{key} was not locked at the gate; it cannot be scored on test")
    if sha256_file(path) != want:
        raise SealedTestError(f"{key} changed after the gate (sha256 mismatch)")
