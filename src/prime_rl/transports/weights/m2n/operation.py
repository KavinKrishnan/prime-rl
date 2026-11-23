"""Deliver an MX operation reference through PrimeRL's broadcast directory."""

import os
import time
from pathlib import Path
from uuid import uuid4

import msgspec

OPERATION_FILE = "m2n-operation.json"


class OperationReference(msgspec.Struct, frozen=True):
    session_id: str
    version: str
    group_id: str
    epoch: int
    geometry_digest: str
    operation_id: str

    def publish(self, path: Path) -> None:
        """Publish complete bytes atomically, refusing to replace an earlier attempt."""
        temporary = path.with_name(f".{path.name}.{uuid4().hex}")
        try:
            temporary.write_bytes(msgspec.json.encode(self))
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def wait_operation(path: Path, expected: OperationReference, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while True:
        try:
            encoded = path.read_bytes()
        except FileNotFoundError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"No M2N operation reference for version {expected.version}: {path}") from None
            time.sleep(min(0.01, remaining))
            continue
        reference = msgspec.json.decode(encoded, type=OperationReference)
        if not reference.operation_id.strip() or msgspec.structs.replace(reference, operation_id="") != expected:
            raise ValueError(
                f"M2N operation reference does not match this session, version, geometry and epoch: {path}"
            )
        return reference.operation_id
